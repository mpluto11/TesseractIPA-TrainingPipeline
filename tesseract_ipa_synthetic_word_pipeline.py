
#!/opt/homebrew/bin/python3.13
"""
Unified Synthetic IPA Training Pipeline
Generates synthetic IPA words, renders to images, and creates BOX files.
Complete end-to-end pipeline for Tesseract OCR training data generation.

NOTE: Uses Python 3.13 specifically for skia-python GPU rendering support.
      Skia not yet available for Python 3.14 (as of Oct 2025).
"""

import random
import subprocess
import sys
import os
import pickle
import hashlib
import threading
import multiprocessing
import time
import atexit
import signal
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed, wait as futures_wait, FIRST_COMPLETED
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from tqdm import tqdm
from completeIPA_inventory_v9 import INVENTORY_WORD_GEN
from tesseract_ipa_config_handling import config_main

# ============================================================================
# STDERR LOGGING CONTROL
# ============================================================================
# Enable stderr logging only when captured by parent process (not standalone)
# Set via environment variable when launching as subprocess
ENABLE_STDERR_LOGGING = os.environ.get('SYNTHETIC_PIPELINE_ENABLE_STDERR_LOGGING', '0') == '1'
STANDALONE_MODE = not ENABLE_STDERR_LOGGING  # True when running directly, False when called as subprocess

def log_stderr(message):
    """Write to stderr only if logging is enabled (subprocess mode)."""
    if ENABLE_STDERR_LOGGING:
        sys.stderr.write(message)
        sys.stderr.flush()

def log_output(message, level="INFO"):
    """Write output to both stderr (if subprocess) and stdout (if standalone).
    
    Args:
        message: Message to output
        level: Log level (INFO, WARNING, ERROR, DEBUG)
    """
    if ENABLE_STDERR_LOGGING:
        # Subprocess mode: write to stderr for parent capture
        sys.stderr.write(f"[{level}] {message}\n" if not message.startswith("[") else f"{message}\n")
        sys.stderr.flush()
    else:
        # Standalone mode: write to stdout for user visibility
        # Strip [LEVEL] prefix if present since we're using print with colors
        msg = message
        if message.startswith("[") and "]" in message:
            msg = message.split("]", 1)[1].strip()
        print(msg)
        

# Import Skia for GPU-accelerated rendering
try:
    import skia
    SKIA_AVAILABLE = True
except ImportError:
    SKIA_AVAILABLE = False
    print(f"{INDENT_L1}⚠️ Skia not available - falling back to PIL only")

# Optional: Load font exclusions for compatibility-aware generation
try:
    sys.path.insert(0, str(Path(__file__).parent / "Fonts" / "font_analysis_outputs"))
    from font_compatibility_exclusions import FONT_EXCLUSIONS_WORDGEN as FONT_EXCLUSIONS
    FONT_EXCLUSIONS_AVAILABLE = True
except ImportError:
    FONT_EXCLUSIONS = {}
    FONT_EXCLUSIONS_AVAILABLE = False



# Constants - Word Generation
DEFAULT_MIN_SYLLABLES = 1
DEFAULT_MAX_SYLLABLES = 5
DEFAULT_MIN_WORDS = 50
DEFAULT_MAX_WORDS = 50
DEFAULT_NUM_IMAGES_PER_FONT = 8000  # Number of PNG/LSTMF files generated per font
WORDS_PER_LINE = 1  # 1 = vertical stacking (column), >1 = horizontal layout (row)

# Probabilities for augmentation
PROB_DIACRITIC = 0.3
PROB_DIACRITIC_STACK = 0.4

# Global executor tracking for cleanup
_active_executors = []

# Register cleanup handlers
atexit.register(_cleanup_executors)
signal.signal(signal.SIGTERM, _signal_handler)
signal.signal(signal.SIGINT, _signal_handler)
MAX_DIACRITIC_STACK = 3
PROB_TIE_BAR = 0.15
PROB_SUPRASEGMENTAL = 0.2
PROB_MODIFIER = 0.15
PROB_SUPERSCRIPT = 0.10
PROB_SUBSCRIPT = 0.08
PROB_SMALLCAP = 0.12

INDENT_L1 = ""
INDENT_L2 = "    "
INDENT_L3 = "        "
INDENT_L4 = "            "


# Syllable patterns with equal weights for OCR training
PATTERNS = [
    ("CV", 1), ("CVC", 1), ("VC", 1), ("CCV", 1), ("CCVC", 1),
    ("VCC", 1), ("CVCC", 1), ("CVCCC", 1), ("VCCC", 1), ("VCCCC", 1),
    ("CCCV", 1), ("CCCVC", 1), ("CCVCC", 1), ("CCCVCC", 1),
    ("CCVCCC", 1), ("CCCVCCC", 1), ("CCCCV", 1),
]

# Constants - Image Rendering (defaults, overridden by config)
DEFAULT_OUTPUT_DIR = "/Users/jmi/Tesseract-Local-mpluto/TessIPA/training_workdir"

# Global configuration values (set by inject_all_config_as_globals)
IMG_DPI = None
FONT_SIZE = None
CELL_PADDING = None # THIS VARIABLE IS FOR TOP, BOTTOM, LEFT, RIGHT CELL PADDING
CHARS_PER_LINE = None
IMAGE_HEIGHT = None
GLOBAL_CONFIG_DATA = None
PADDING_X = None # THIS VARIABLE IS FOR IMAGE BORDER PADDING, NOT CELL PADDING
PADDING_Y = None # THIS VARIABLE IS FOR IMAGE BORDER PADDING, NOT CELL PADDING

# Glyph cache configuration (available from config system)
STABILITY_TEST_RENDERS = None
CONSENSUS_THRESHOLD = None
CACHE_DIR = None

# Font configuration (available from config system)
FONTS_DIR = None

# System hardware specifications - populated during initialization
SYSTEM_CPU_CORES: int = None           # Total CPU cores (logical, includes hyperthreading)
SYSTEM_PHYSICAL_CORES: int = None      # Physical CPU cores only
SYSTEM_MEMORY_GB: float = None         # Total system RAM in GB
SYSTEM_AVAILABLE_MEMORY_GB: float = None  # Available RAM for training (75% of total)
SYSTEM_CLASS: str = None               # Hardware tier classification (tier1-tier5)
SYSTEM_DETECTION_METHOD: str = None    # How hardware was detected (psutil, fallback, etc.)


def _cleanup_executors():
    """Clean up any active ProcessPoolExecutor instances on exit.
    
    Aggressively terminates worker processes to prevent orphans.
    """
    if not _active_executors:
        return
        
    for executor in _active_executors:
        try:
            # Cancel pending futures
            executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
    
    # Force-kill any remaining child processes
    try:
        current_process = multiprocessing.current_process()
        parent = multiprocessing.parent_process()
        
        # Only clean up if we're the main process
        if parent is None:
            for child in multiprocessing.active_children():
                try:
                    child.terminate()
                    child.join(timeout=1)
                    if child.is_alive():
                        child.kill()
                except Exception:
                    pass
    except Exception:
        pass

def _signal_handler(signum, frame):
    """Handle termination signals to clean up child processes."""
    _cleanup_executors()
    sys.exit(130 if signum == signal.SIGINT else 1)

# ============================================================================
# CONFIGURATION MANAGEMENT - Load config values from main training pipeline
# ============================================================================

def inject_all_config_as_globals():
    """Load configuration and set essential global variables for image rendering.
    
    Uses the same configuration system as the main training script to ensure
    consistent image rendering parameters (font size, padding, DPI, etc.).
    """
    global IMG_DPI, FONT_SIZE, CELL_PADDING, CHARS_PER_LINE, PADDING_X, PADDING_Y
    global IMAGE_HEIGHT, GLOBAL_CONFIG_DATA
    global STABILITY_TEST_RENDERS, CONSENSUS_THRESHOLD, CACHE_DIR
    global FONTS_DIR
    global SYSTEM_CPU_CORES, SYSTEM_PHYSICAL_CORES, SYSTEM_MEMORY_GB
    global SYSTEM_AVAILABLE_MEMORY_GB, SYSTEM_CLASS, SYSTEM_DETECTION_METHOD
    
    log_output("Configuration system initializing...")
    
    
    # Load configuration using main training pipeline config system
    config_result = config_main()
    if not config_result['success']:
        log_output(f"Configuration system failed: {', '.join(config_result['issues'])}", "ERROR")
        
        raise Exception(f"Configuration system failed: {', '.join(config_result['issues'])}")
    
    config_data = config_result['data']
    log_output("Configuration loaded successfully")
    
    
    # Extract configuration sections
    image_config = config_data['image']
    training_config = config_data['training']
    startup_config = config_data['startup']
    fonts_config = config_data.get('fonts', {})
    
    # Detect system hardware specifications
    from tesseract_ipa_config_handling import get_system_resources
    system_resources = get_system_resources()
    SYSTEM_CPU_CORES = system_resources['cpu_cores']
    SYSTEM_PHYSICAL_CORES = system_resources['physical_cores']
    SYSTEM_MEMORY_GB = system_resources['memory_gb']
    SYSTEM_AVAILABLE_MEMORY_GB = system_resources['available_memory_gb']
    SYSTEM_CLASS = system_resources['system_class']
    SYSTEM_DETECTION_METHOD = system_resources['detection_method']
    
    # Set image rendering globals from config
    IMG_DPI = image_config['dpi']
    FONT_SIZE = image_config['font_size']
    CELL_PADDING = image_config['cell_padding']
    CHARS_PER_LINE = image_config['chars_per_line']
    PADDING_X = image_config['padding_x']
    PADDING_Y = image_config['padding_y']
    IMAGE_HEIGHT = image_config.get('image_height', None)
    
    # Set glyph cache/training globals from config
    STABILITY_TEST_RENDERS = training_config['stability_test_renders']
    CONSENSUS_THRESHOLD = training_config['consensus_threshold']
    CACHE_DIR = startup_config['cache_dir']
    
    # Set font-related globals from config
    FONTS_DIR = startup_config.get('fonts_dir', None)
    
    # Store complete config data for access by other functions
    GLOBAL_CONFIG_DATA = config_data
    
    # Log configuration summary (only in subprocess mode - standalone shows in main())
    if ENABLE_STDERR_LOGGING:
        log_stderr("[INFO] Image rendering parameters:\n")
        log_stderr(f"[INFO]   Font size: {FONT_SIZE}pt\n")
        log_stderr(f"[INFO]   DPI: {IMG_DPI}\n")
        log_stderr(f"[INFO]   Padding: X={PADDING_X}px, Y={PADDING_Y}px\n")
        log_stderr(f"[INFO]   Cell padding: {CELL_PADDING}px\n")
        log_stderr(f"[DEBUG] Training parameters:\n")
        log_stderr(f"[DEBUG]   Stability test renders: {STABILITY_TEST_RENDERS}\n")
        log_stderr(f"[DEBUG]   Consensus threshold: {CONSENSUS_THRESHOLD}\n")
        log_stderr(f"[DEBUG] Directory paths:\n")
        log_stderr(f"[DEBUG]   Cache dir: {CACHE_DIR}\n")
        log_stderr(f"[DEBUG]   Fonts dir: {FONTS_DIR}\n")
    
    
    return config_data


# ============================================================================
# FONT DISCOVERY - Discover and validate font files
# ============================================================================

def font_discovery_main():
    """Discover and validate font files from FONTS_DIR.
    
    Returns:
        list: List of (font_name, font_path) tuples for valid fonts
    """
    print(f"{INDENT_L1}\n" + "=" * 70)
    print(f"{INDENT_L1}FONT DISCOVERY")
    print(f"{INDENT_L1}=" * 70)
    
    log_stderr("[INFO] Font discovery started\n")
    
    
    if not FONTS_DIR:
        print(f"{INDENT_L1}❌ FONTS_DIR not configured")
        log_stderr("[ERROR] FONTS_DIR not configured\n")
        
        return []
    
    if not os.path.exists(FONTS_DIR):
        print(f"❌ FONTS_DIR does not exist: {FONTS_DIR}")
        log_stderr(f"[ERROR] FONTS_DIR does not exist: {FONTS_DIR}\n")
        
        return []
    
    print(f"🔍 Scanning directory: {FONTS_DIR}")
    log_stderr(f"[INFO] Scanning directory: {FONTS_DIR}\n")
    
    
    discovered_fonts = []
    skipped_fonts = []
    
    for item in os.listdir(FONTS_DIR):
        item_path = os.path.join(FONTS_DIR, item)
        
        # Check if file and has valid font extension
        if os.path.isfile(item_path) and item.lower().endswith(('.ttf', '.otf')):
            # Validate font can be loaded
            try:
                test_font = ImageFont.truetype(item_path, 12)
                discovered_fonts.append((item, item_path))
                log_stderr(f"[DEBUG] Font loaded: {item}\n")
                log_stderr(f"[DEBUG]   Path: {item_path}\n")
                
            except Exception as e:
                print(f"{INDENT_L2}⚠️ Skipped {item}: {str(e)}")
                skipped_fonts.append((item, str(e)))
                log_stderr(f"[WARNING] Font skipped: {item}\n")
                log_stderr(f"[WARNING]   Reason: {str(e)}\n")
                
    
    print(f"✅ Discovered {len(discovered_fonts)} valid fonts")
    if skipped_fonts:
        print(f"{INDENT_L2}⚠️ Skipped {len(skipped_fonts)} fonts")
    
    log_stderr(f"[INFO] Font discovery complete: {len(discovered_fonts)} valid fonts\n")
    if skipped_fonts:
        log_stderr(f"[WARNING] Skipped {len(skipped_fonts)} fonts due to load failures\n")
    
    
    return discovered_fonts


# ============================================================================
# FONT EXCLUSIONS - Generate and load font-specific character exclusions
# ============================================================================

def font_exclusions_main():
    """Generate up-to-date font exclusions by running compatibility checker.
    
    Returns:
        dict: exclusions_dict[font_path] = [(category_name, excluded_chars), ...]
    """
    print(f"{INDENT_L1}\n" + "=" * 70)
    print(f"{INDENT_L1}FONT EXCLUSIONS GENERATION")
    print(f"{INDENT_L1}=" * 70)
    
    log_stderr("[INFO] Font exclusions generation started\n")
    
    
    # Run font compatibility checker to generate fresh exclusions
    print(f"{INDENT_L1}🔄 Running font compatibility checker...")
    
    # Pass fonts directory to compatibility checker to ensure it uses the same directory
    checker_cmd = ["python3", "font_compatibility_checker.py", "--generate-all-reports"]
    if FONTS_DIR:
        checker_cmd.extend(["--fonts-dir", FONTS_DIR])
    
    log_stderr(f"[INFO] Running compatibility checker: {' '.join(checker_cmd)}\n")
    
    
    result = subprocess.run(
        checker_cmd,
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=True,
        text=True,
        timeout=30
    )
    
    if result.returncode != 0:
        print(f"❌ Font compatibility checker failed: {result.stderr}")
        print(f"{INDENT_L1}⚠️ Continuing with existing exclusions if available")
        log_stderr("[WARNING] Font compatibility checker failed\n")
        log_stderr(f"[WARNING]   Return code: {result.returncode}\n")
        log_stderr(f"[WARNING]   Stderr: {result.stderr[:200]}\n")
        log_stderr("[WARNING] Continuing with existing exclusions if available\n")
        
    else:
        print(f"{INDENT_L1}✅ Font compatibility checker completed")
        log_stderr("[INFO] Font compatibility checker completed successfully\n")
        # Log subset of checker output for debugging font discovery issues
        if result.stdout:
            stdout_lines = result.stdout.strip().split('\n')
            log_stderr(f"[DEBUG] Checker output ({len(stdout_lines)} lines):\n")
            # Log first 10 and last 5 lines for context
            for line in stdout_lines[:10]:
                log_stderr(f"[DEBUG]   {line}\n")
            if len(stdout_lines) > 15:
                log_stderr(f"[DEBUG]   ... ({len(stdout_lines) - 15} lines omitted) ...\n")
                for line in stdout_lines[-5:]:
                    log_stderr(f"[DEBUG]   {line}\n")
        
    
    # Load generated exclusions from the correct fonts directory
    fonts_dir_to_use = FONTS_DIR if FONTS_DIR else "./fonts"
    exclusions_file_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        fonts_dir_to_use, "font_analysis_outputs", "font_compatibility_exclusions_wordgen.py"
    )
    
    if not os.path.exists(exclusions_file_path):
        print(f"❌ Exclusions file not found: {exclusions_file_path}")
        print(f"{INDENT_L1}⚠️ Using full character set for all fonts")
        log_stderr(f"[ERROR] Exclusions file not found: {exclusions_file_path}\n")
        log_stderr("[WARNING] Using full character set for all fonts\n")
        
        return {}
    
    print(f"📂 Loading exclusions from: {exclusions_file_path}")
    log_stderr(f"[INFO] Loading exclusions from: {exclusions_file_path}\n")
    
    
    # Import exclusions module dynamically
    import importlib.util
    spec = importlib.util.spec_from_file_location("font_exclusions", exclusions_file_path)
    if spec is None or spec.loader is None:
        print(f"{INDENT_L1}❌ Failed to create module spec")
        log_stderr("[ERROR] Failed to create module spec for exclusions\n")
        
        return {}
    
    font_exclusions_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(font_exclusions_module)
    
    if not hasattr(font_exclusions_module, 'FONT_EXCLUSIONS_WORDGEN'):
        print(f"{INDENT_L1}❌ FONT_EXCLUSIONS_WORDGEN not found in exclusions file")
        log_stderr("[ERROR] FONT_EXCLUSIONS_WORDGEN not found in exclusions module\n")
        
        return {}
    
    exclusions_data = font_exclusions_module.FONT_EXCLUSIONS_WORDGEN
    
    # Font checker now generates: {"font": [("category", "chars"), ...], ...}
    # This is already the format we need - tuple list format
    # No conversion needed
    
    # Calculate summary statistics
    total_excluded = 0
    fonts_with_exclusions = 0
    for font_name, exclusion_groups in exclusions_data.items():
        if exclusion_groups:
            excluded_count = sum(len(chars.split()) for _, chars in exclusion_groups)
            total_excluded += excluded_count
            fonts_with_exclusions += 1
            log_stderr(f"[DEBUG] Font exclusions: {font_name} → {excluded_count} chars\n")
        else:
            log_stderr(f"[DEBUG] Font full support: {font_name}\n")
    
    print(f"✅ Loaded exclusions for {len(exclusions_data)} fonts")
    if fonts_with_exclusions > 0:
        print(f"{INDENT_L2}{fonts_with_exclusions} fonts with exclusions, {total_excluded} total characters excluded")
    
    log_stderr(f"[INFO] Loaded exclusions for {len(exclusions_data)} fonts\n")
    log_stderr(f"[INFO] Exclusions summary: {fonts_with_exclusions}/{len(exclusions_data)} fonts have exclusions\n")
    log_stderr(f"[INFO] Total excluded characters across all fonts: {total_excluded}\n")
    

    return exclusions_data
# ============================================================================
# CORPUS GENERATION - Generate synthetic IPA word corpus
# ============================================================================

def extract_vowels_consonants(font_exclusions=None):
    """Extract vowels and consonants from INVENTORY_WORD_GEN."""
    vowels = []
    consonants = []
    
    excluded_chars = set()
    if font_exclusions:
        for category_name, chars_str in font_exclusions:
            excluded_chars.update(chars_str.split())
    
    for name, chars in INVENTORY_WORD_GEN:
        char_list = chars.split()
        
        if font_exclusions:
            char_list = [c for c in char_list if c not in excluded_chars]
        
        if 'vowel' in name:
            vowels.extend(char_list)
        elif 'consonant' in name:
            consonants.extend(char_list)
    
    return vowels, consonants


def extract_diacritics_and_tiebars():
    """Extract all marker types from INVENTORY_WORD_GEN."""
    diacritics = []
    tie_bars = []
    suprasegmentals = []
    modifiers = []
    superscripts = []
    subscripts = []
    smallcaps = []
    
    for name, chars in INVENTORY_WORD_GEN:
        if 'combining_diacritics' in name:
            diacritics.extend(chars.split())
        elif name == 'tie_diacritics':
            tie_bars.extend(chars.split())
        elif name == 'ipa_suprasegmentals':
            suprasegmentals.extend(chars.split())
        elif name == 'modifiers_spaced':
            modifiers.extend(chars.split())
        elif name == 'superscripts_spaced':
            superscripts.extend(chars.split())
        elif name == 'subscripts_spaced':
            subscripts.extend(chars.split())
        elif name == 'smallcaps_spaced':
            smallcaps.extend(chars.split())
    
    return diacritics, tie_bars, suprasegmentals, modifiers, superscripts, subscripts, smallcaps


def generate_syllable(vowels, consonants):
    """Generate single syllable using weighted pattern selection."""
    pattern = random.choices(
        [p[0] for p in PATTERNS],
        weights=[p[1] for p in PATTERNS]
    )[0]
    
    syllable = ""
    for char in pattern:
        if char == 'V':
            syllable += random.choice(vowels)
        else:
            syllable += random.choice(consonants)
    
    return syllable


def add_diacritics(text, diacritics, prob=PROB_DIACRITIC, stack_prob=PROB_DIACRITIC_STACK, max_stack=MAX_DIACRITIC_STACK):
    """Add combining diacritics to random characters with stacking support."""
    result = ""
    for char in text:
        result += char
        
        if random.random() < prob:
            result += random.choice(diacritics)
            
            stacked = 1
            while stacked < max_stack and random.random() < stack_prob:
                result += random.choice(diacritics)
                stacked += 1
    
    return result


def add_tie_bars(text, tie_bars, consonants, prob=PROB_TIE_BAR):
    """Add tie bars between adjacent consonants."""
    import unicodedata
    
    chars = list(text)
    result = []
    
    i = 0
    while i < len(chars):
        result.append(chars[i])
        
        if i < len(chars) - 1:
            current_base = chars[i]
            if unicodedata.category(current_base) == 'Mn':
                i += 1
                continue
            
            next_idx = i + 1
            while next_idx < len(chars) and unicodedata.category(chars[next_idx]) == 'Mn':
                next_idx += 1
            
            if next_idx < len(chars):
                next_base = chars[next_idx]
                
                current_is_cons = current_base in consonants
                next_is_cons = next_base in consonants
                
                if current_is_cons and next_is_cons and random.random() < prob:
                    result.append(random.choice(tie_bars))
        
        i += 1
    
    return ''.join(result)


def add_spaced_modifiers(text, modifiers, consonants, prob=PROB_MODIFIER):
    """Add spaced modifiers after consonants."""
    result = []
    for char in text:
        result.append(char)
        if char in consonants and random.random() < prob:
            result.append(random.choice(modifiers))
    return ''.join(result)


def add_superscripts(text, superscripts, prob=PROB_SUPERSCRIPT):
    """Add superscripts after any character."""
    result = []
    for char in text:
        result.append(char)
        if random.random() < prob:
            result.append(random.choice(superscripts))
    return ''.join(result)


def add_subscripts(text, subscripts, prob=PROB_SUBSCRIPT):
    """Add subscripts after any character."""
    result = []
    for char in text:
        result.append(char)
        if random.random() < prob:
            result.append(random.choice(subscripts))
    return ''.join(result)


def add_smallcaps(text, smallcaps, prob=PROB_SMALLCAP):
    """Replace random characters with small caps variants."""
    import unicodedata
    result = []
    for char in text:
        if unicodedata.category(char) != 'Mn' and random.random() < prob:
            result.append(random.choice(smallcaps))
        else:
            result.append(char)
    return ''.join(result)


def add_suprasegmentals(word, suprasegmentals, vowels, prob=PROB_SUPRASEGMENTAL):
    """Add stress marks or length markers to word at vowel positions."""
    import unicodedata
    
    if random.random() > prob or not suprasegmentals:
        return word
    
    mark = random.choice(suprasegmentals)
    
    stress_marks = {'ˈ', 'ˌ'}
    length_marks = {'ː', 'ˑ'}
    
    chars = list(word)
    vowel_positions = []
    for i, char in enumerate(chars):
        if unicodedata.category(char) != 'Mn' and char in vowels:
            vowel_positions.append(i)
    
    if not vowel_positions:
        return mark + word
    
    target_pos = random.choice(vowel_positions)
    
    if mark in stress_marks:
        chars.insert(target_pos, mark)
    elif mark in length_marks:
        insert_pos = target_pos + 1
        while insert_pos < len(chars) and unicodedata.category(chars[insert_pos]) == 'Mn':
            insert_pos += 1
        chars.insert(insert_pos, mark)
    else:
        if random.random() < 0.5:
            chars.insert(target_pos, mark)
        else:
            insert_pos = target_pos + 1
            while insert_pos < len(chars) and unicodedata.category(chars[insert_pos]) == 'Mn':
                insert_pos += 1
            chars.insert(insert_pos, mark)
    
    return ''.join(chars)


def generate_word(vowels, consonants, diacritics, tie_bars, suprasegmentals, modifiers, superscripts, subscripts, smallcaps, min_syllables=DEFAULT_MIN_SYLLABLES, max_syllables=DEFAULT_MAX_SYLLABLES):
    """Generate synthetic word with all IPA marker types."""
    num_syllables = random.randint(min_syllables, max_syllables)
    word = ""
    
    for _ in range(num_syllables):
        word += generate_syllable(vowels, consonants)
    
    word = add_diacritics(word, diacritics)
    word = add_tie_bars(word, tie_bars, consonants)
    word = add_spaced_modifiers(word, modifiers, consonants)
    word = add_superscripts(word, superscripts)
    word = add_subscripts(word, subscripts)
    word = add_smallcaps(word, smallcaps)
    word = add_suprasegmentals(word, suprasegmentals, vowels)
    
    return word


def generate_word_line(vowels, consonants, diacritics, tie_bars, suprasegmentals, modifiers, superscripts, subscripts, smallcaps, min_words=DEFAULT_MIN_WORDS, max_words=DEFAULT_MAX_WORDS, min_syllables=DEFAULT_MIN_SYLLABLES, max_syllables=DEFAULT_MAX_SYLLABLES):
    """Generate line with 4-5 space-separated words."""
    num_words = random.randint(min_words, max_words)
    words = [generate_word(vowels, consonants, diacritics, tie_bars, suprasegmentals,
                          modifiers, superscripts, subscripts, smallcaps,
                          min_syllables, max_syllables) for _ in range(num_words)]
    
    return ' '.join(words)


def corpus_generation_main(num_lines=DEFAULT_NUM_IMAGES_PER_FONT):
    """Generate base synthetic word corpus from INVENTORY_WORD_GEN."""
    print(f"{INDENT_L1}\n" + "=" * 70)
    print(f"{INDENT_L1}CORPUS GENERATION")
    print(f"{INDENT_L1}=" * 70)
    
    log_stderr(f"[INFO] Corpus generation started (target: {num_lines:,} lines)\n")
    
    
    vowels, consonants = extract_vowels_consonants()
    diacritics, tie_bars, suprasegmentals, modifiers, superscripts, subscripts, smallcaps = extract_diacritics_and_tiebars()
    
    print(f"📊 Inventory statistics:")
    print(f"{INDENT_L2}Vowels: {len(vowels)}")
    print(f"{INDENT_L2}Consonants: {len(consonants)}")
    print(f"{INDENT_L2}Diacritics: {len(diacritics)}")
    print(f"{INDENT_L2}Tie bars: {len(tie_bars)}")
    print(f"{INDENT_L2}Suprasegmentals: {len(suprasegmentals)}")
    print(f"{INDENT_L2}Modifiers: {len(modifiers)}")
    print(f"{INDENT_L2}Superscripts: {len(superscripts)}")
    print(f"{INDENT_L2}Subscripts: {len(subscripts)}")
    print(f"{INDENT_L2}Small caps: {len(smallcaps)}")
    
    log_stderr("[INFO] Inventory statistics:\n")
    log_stderr(f"[INFO]   Vowels: {len(vowels)}\n")
    log_stderr(f"[INFO]   Consonants: {len(consonants)}\n")
    log_stderr(f"[INFO]   Diacritics: {len(diacritics)}\n")
    log_stderr(f"[INFO]   Tie bars: {len(tie_bars)}\n")
    log_stderr(f"[INFO]   Suprasegmentals: {len(suprasegmentals)}\n")
    log_stderr(f"[INFO]   Modifiers: {len(modifiers)}\n")
    log_stderr(f"[INFO]   Superscripts: {len(superscripts)}\n")
    log_stderr(f"[INFO]   Subscripts: {len(subscripts)}\n")
    log_stderr(f"[INFO]   Small caps: {len(smallcaps)}\n")
    log_stderr(f"[DEBUG] Syllable patterns: {len(PATTERNS)} patterns\n")
    
    
    print(f"\n🔄 Generating {num_lines:,} synthetic word lines...")
    
    corpus = []
    sample_words = []  # Collect first 5 for debugging
    
    # Use tqdm for progress tracking
    for i in tqdm(
            range(num_lines),
            desc="Corpus generation",
            unit="line",
            colour="green",
            position=0,
            leave=True):
        line_id = f"synthetic_{i+1:06d}"
        word_line = generate_word_line(vowels, consonants, diacritics, tie_bars, suprasegmentals, modifiers, superscripts, subscripts, smallcaps)
        corpus.append((line_id, word_line))
        
        # Collect samples for debugging
        if i < 5:
            sample_words.append(word_line)
    
    print(f"\n✅ Generated {len(corpus):,} word lines")
    log_stderr(f"[INFO] Corpus generation complete: {len(corpus):,} lines\n")
    
    # Log sample words for verification
    log_stderr("[DEBUG] Sample generated words:\n")
    for i, sample in enumerate(sample_words, 1):
        log_stderr(f"[DEBUG]   {i}. {sample}\n")
    
    # Calculate character distribution
    all_text = ' '.join(line for _, line in corpus)
    unique_chars = set(all_text)
    log_stderr(f"[DEBUG] Character distribution: {len(unique_chars)} unique characters in corpus\n")
    
    
    return corpus


# ============================================================================
# CORPUS FILTERING - Apply font-specific character filtering with fallback replacement
# ============================================================================

def replace_incompatible_chars(word, excluded_chars, compatible_vowels, compatible_consonants, compatible_diacritics, compatible_tie_bars, compatible_suprasegmentals, all_vowels_set, all_consonants_set, all_diacritics_set, 
                              all_tie_bars_set, all_suprasegmentals_set):
    """Replace incompatible characters with random compatible alternatives.
    
    Args:
        word: Input word string
        excluded_chars: Set of characters to replace
        compatible_vowels: List of compatible vowel replacements
        compatible_consonants: List of compatible consonant replacements
        compatible_diacritics: List of compatible diacritic replacements
        compatible_tie_bars: List of compatible tie bar replacements
        compatible_suprasegmentals: List of compatible suprasegmental replacements
        all_vowels_set: Set of all vowels for categorization
        all_consonants_set: Set of all consonants for categorization
        all_diacritics_set: Set of all diacritics for categorization
        all_tie_bars_set: Set of all tie bars for categorization
        all_suprasegmentals_set: Set of all suprasegmentals for categorization
        
    Returns:
        str: Word with incompatible characters replaced
    """
    import unicodedata
    
    result = []
    i = 0
    chars = list(word)
    
    while i < len(chars):
        char = chars[i]
        
        # Handle combining marks
        if unicodedata.category(char) == 'Mn':
            if char not in excluded_chars:
                result.append(char)
            elif char in all_diacritics_set and compatible_diacritics:
                result.append(random.choice(compatible_diacritics))
            elif char in all_tie_bars_set and compatible_tie_bars:
                result.append(random.choice(compatible_tie_bars))
            i += 1
            continue
        
        # Handle base characters
        if char in excluded_chars:
            if char in all_vowels_set:
                if compatible_vowels:
                    result.append(random.choice(compatible_vowels))
            elif char in all_consonants_set:
                if compatible_consonants:
                    result.append(random.choice(compatible_consonants))
            elif char in all_diacritics_set:
                if compatible_diacritics:
                    result.append(random.choice(compatible_diacritics))
            elif char in all_tie_bars_set:
                if compatible_tie_bars:
                    result.append(random.choice(compatible_tie_bars))
            elif char in all_suprasegmentals_set:
                if compatible_suprasegmentals:
                    result.append(random.choice(compatible_suprasegmentals))
            # If no category match or no compatible replacement, skip the character
        else:
            result.append(char)
        
        i += 1
    
    return ''.join(result)


def corpus_filtering_main(base_corpus, fonts, exclusions_data):
    """Filter base corpus for each font, applying character replacement for exclusions.
    
    Args:
        base_corpus: List of (line_id, word_line) tuples
        fonts: List of (font_name, font_path) tuples
        exclusions_data: Dict mapping font_name to [(category, excluded_chars), ...]
        
    Returns:
        dict: filtered_corpus[font_path] = [(line_id, filtered_word_line), ...]
    """
    log_stderr(f"[INFO] Corpus filtering started for {len(fonts)} fonts\n")
    
    
    # Extract all character sets for categorization
    all_vowels, all_consonants = extract_vowels_consonants()
    all_diacritics, all_tie_bars, all_suprasegmentals, modifiers, superscripts, subscripts, smallcaps = extract_diacritics_and_tiebars()
    
    all_vowels_set = set(all_vowels)
    all_consonants_set = set(all_consonants)
    all_diacritics_set = set(all_diacritics)
    all_tie_bars_set = set(all_tie_bars)
    all_suprasegmentals_set = set(all_suprasegmentals)
    
    log_stderr("[DEBUG] Base corpus character sets:\n")
    log_stderr(f"[DEBUG]   All vowels: {len(all_vowels_set)}\n")
    log_stderr(f"[DEBUG]   All consonants: {len(all_consonants_set)}\n")
    log_stderr(f"[DEBUG]   All diacritics: {len(all_diacritics_set)}\n")
    log_stderr(f"[DEBUG]   All tie bars: {len(all_tie_bars_set)}\n")
    log_stderr(f"[DEBUG]   All suprasegmentals: {len(all_suprasegmentals_set)}\n")
    
    
    filtered_corpus_dict = {}
    
    
    for font_name, font_path in fonts:
        log_stderr(f"[INFO] Processing font: {font_name}\n")
        
        # Get font-specific exclusions with case-insensitive matching
        font_name_stem = Path(font_path).stem
        
        # Try exact match first (case-insensitive)
        font_exclusions = None
        matched_key = None
        
        for exclusion_key in exclusions_data.keys():
            if font_name_stem.lower() == exclusion_key.lower():
                font_exclusions = exclusions_data[exclusion_key]
                matched_key = exclusion_key
                break
        
        log_stderr(f"[DEBUG] Font path stem: '{font_name_stem}'\n")
        if font_exclusions:
            log_stderr(f"[INFO] Exclusion match: '{font_name_stem}' → '{matched_key}'\n")
        else:
            log_stderr(f"[WARNING] No exclusion match for '{font_name_stem}'\n")
            log_stderr(f"[DEBUG] Available keys (first 5): {list(exclusions_data.keys())[:5]}\n")
        
        
        if not font_exclusions:
            log_stderr(f"[INFO] Font '{font_name}': No exclusions, using base corpus\n")
            
            filtered_corpus_dict[font_path] = base_corpus
            continue
        
        # Build excluded characters set from Unicode escape sequences
        # Note: Python's import mechanism already decodes \UXXXXXXXX escapes to actual Unicode chars
        excluded_chars = set()
        for category_name, chars_str in font_exclusions:
            # chars_str is already decoded by Python import (e.g., "ᷓ ᷔ ᷕ ...")
            # Split on spaces to get individual characters
            chars_list = chars_str.split()
            excluded_chars.update(chars_list)
        
        log_stderr(f"[INFO] Font '{font_name}': Excluding {len(excluded_chars)} characters\n")
        
        
        # Build compatible character sets (all chars minus excluded)
        compatible_vowels = [v for v in all_vowels if v not in excluded_chars]
        compatible_consonants = [c for c in all_consonants if c not in excluded_chars]
        compatible_diacritics = [d for d in all_diacritics if d not in excluded_chars]
        compatible_tie_bars = [t for t in all_tie_bars if t not in excluded_chars]
        compatible_suprasegmentals = [s for s in all_suprasegmentals if s not in excluded_chars]
        
        log_stderr(f"[DEBUG] Font '{font_name}': Compatible characters:\n")
        log_stderr(f"[DEBUG]   Vowels: {len(compatible_vowels)}/{len(all_vowels)}\n")
        log_stderr(f"[DEBUG]   Consonants: {len(compatible_consonants)}/{len(all_consonants)}\n")
        log_stderr(f"[DEBUG]   Diacritics: {len(compatible_diacritics)}/{len(all_diacritics)}\n")
        log_stderr(f"[DEBUG]   Tie bars: {len(compatible_tie_bars)}/{len(all_tie_bars)}\n")
        log_stderr(f"[DEBUG]   Suprasegmentals: {len(compatible_suprasegmentals)}/{len(all_suprasegmentals)}\n")
        
        
        # Filter corpus for this font with character replacement tracking
        font_corpus = []
        total_replacements = 0
        words_with_replacements = 0
        
        for line_id, word_line in base_corpus:
            word_list = word_line.split()
            processed_words = []
            
            for word in word_list:
                processed_word = replace_incompatible_chars(
                    word, excluded_chars,
                    compatible_vowels, compatible_consonants, compatible_diacritics,
                    compatible_tie_bars, compatible_suprasegmentals,
                    all_vowels_set, all_consonants_set, all_diacritics_set,
                    all_tie_bars_set, all_suprasegmentals_set
                )
                processed_words.append(processed_word)
                
                # Track replacements for debugging
                if processed_word != word:
                    total_replacements += 1
                    words_with_replacements += 1
            
            filtered_word_line = ' '.join(processed_words)
            font_corpus.append((line_id, filtered_word_line))
        
        filtered_corpus_dict[font_path] = font_corpus
        log_stderr(f"[INFO] Font '{font_name}': Filtered {len(font_corpus):,} lines\n")
        log_stderr(f"[DEBUG] Font '{font_name}': Replacement stats:\n")
        log_stderr(f"[DEBUG]   Words modified: {words_with_replacements:,}\n")
        log_stderr(f"[DEBUG]   Total replacements: {total_replacements:,}\n")
    
    log_stderr(f"[INFO] Corpus filtering complete for {len(filtered_corpus_dict)} fonts\n")
    
    
    return filtered_corpus_dict


# ============================================================================
# IMAGE RENDERING FUNCTIONS - Baseline-anchored multi-word rendering
# ============================================================================

def render_multiword_with_baseline_pil(words, font_path, font_size, output_dir, image_id):
    """Render multiple words in single image with cell-based layout and baseline normalization.
    
    Uses cell-based rendering from main training script with baseline-aware positioning
    to prevent clipping of stacked diacritics while maintaining alignment.
    
    Args:
        words: List of word strings
        font_path: Path to font file
        font_size: Font size in points
        output_dir: Output directory for PNG
        image_id: Unique identifier for output file
        
    Returns:
        dict: {'success': bool, 'output_path': str, 'img_width': int, 'img_height': int,
               'baseline_y': int, 'word_positions': list, 'error': str}
    """
    # ProcessPoolExecutor compatibility: Load config if globals not initialized
    global FONT_SIZE, CELL_PADDING, PADDING_X, PADDING_Y
    if FONT_SIZE is None or CELL_PADDING is None:
        inject_all_config_as_globals()
    
    result = {
        'success': False,
        'output_path': None,
        'img_width': 0,
        'img_height': 0,
        'baseline_y': 0,
        'word_positions': [],
        'error': None
    }
    
    try:
        font = ImageFont.truetype(font_path, font_size)
        
        cell_padding = CELL_PADDING
        padding_x = PADDING_X
        padding_y = PADDING_Y
        
        # STEP 1: Measure all words using baseline anchor
        max_word_ascent = 0
        max_word_descent = 0
        word_measurements = []
        
        for word in words:
            # Use baseline anchor for proper measurements
            word_bbox = font.getbbox(word, anchor="ls")
            
            # With anchor="ls": y0 negative (above baseline), y1 positive (below baseline)
            ascent = abs(word_bbox[1])
            descent = abs(word_bbox[3])
            width = word_bbox[2] - word_bbox[0]
            
            word_measurements.append({
                'word': word,
                'width': width,
                'ascent': ascent,
                'descent': descent
            })
            
            max_word_ascent = max(max_word_ascent, ascent)
            max_word_descent = max(max_word_descent, descent)
        
        # STEP 2: Calculate uniform cell height
        min_cell_height = int(font_size * 1.5)
        
        max_ascent_total = max_word_ascent + (cell_padding // 2)
        max_descent_total = max_word_descent + (cell_padding // 2)
        
        cell_content_height = max_ascent_total + max_descent_total
        cell_height = max(cell_content_height, min_cell_height)
        
        # Baseline always from top
        cell_baseline_y = max_ascent_total
        
        # STEP 3: Calculate cell widths
        word_spacing = int(font_size * 0.4)
        min_cell_width = int(font_size * 1.2)
        
        cell_widths = []
        for measurement in word_measurements:
            cell_width = max(measurement['width'] + (2 * cell_padding), min_cell_width)
            cell_widths.append(cell_width)
        
        # STEP 4: Calculate image dimensions (vertical stacking when WORDS_PER_LINE = 1)
        if WORDS_PER_LINE == 1:
            # Vertical layout: max width, sum of heights
            total_width = (2 * padding_x) + max(cell_widths)
            total_height = (2 * padding_y) + (len(words) * cell_height) + (word_spacing * (len(words) - 1))
        else:
            # Horizontal layout: sum of widths, single height
            total_width = (2 * padding_x) + sum(cell_widths) + (word_spacing * (len(words) - 1))
            total_height = (2 * padding_y) + cell_height
        baseline_y = padding_y + cell_baseline_y
        
        # STEP 5: Render
        img = Image.new("L", (total_width, total_height), color=255)
        draw = ImageDraw.Draw(img)
        
        if WORDS_PER_LINE == 1:
            # Vertical stacking: fixed x, varying y
            y_offset = padding_y
            word_positions = []
            
            for measurement, cell_width in zip(word_measurements, cell_widths):
                word = measurement['word']
                word_width = measurement['width']
                
                cell_x_start = padding_x
                cell_x_end = padding_x + max(cell_widths)
                cell_y_start = y_offset
                cell_y_end = y_offset + cell_height
                
                # Center word horizontally in cell
                word_x = cell_x_start + (max(cell_widths) - word_width) // 2
                current_baseline_y = y_offset + cell_baseline_y
                
                # Render with baseline anchor
                draw.text((word_x, current_baseline_y), word, font=font, fill=0, anchor="ls")
                
                word_positions.append({
                    'word': word,
                    'x_start': word_x,
                    'x_end': word_x + word_width,
                    'y_baseline': current_baseline_y,
                    'cell_x_start': cell_x_start,
                    'cell_x_end': cell_x_end,
                    'cell_y_start': cell_y_start,
                    'cell_y_end': cell_y_end
                })
                
                y_offset += cell_height + word_spacing
        else:
            # Horizontal layout: varying x, fixed y
            x_offset = padding_x
            word_positions = []
            
            for measurement, cell_width in zip(word_measurements, cell_widths):
                word = measurement['word']
                word_width = measurement['width']
                
                cell_x_start = x_offset
                cell_x_end = x_offset + cell_width
                cell_y_start = padding_y
                cell_y_end = padding_y + cell_height
                
                # Center word horizontally in cell
                word_x = cell_x_start + (cell_width - word_width) // 2
                
                # Render with baseline anchor
                draw.text((word_x, baseline_y), word, font=font, fill=0, anchor="ls")
                
                word_positions.append({
                    'word': word,
                    'x_start': word_x,
                    'x_end': word_x + word_width,
                    'y_baseline': baseline_y,
                    'cell_x_start': cell_x_start,
                    'cell_x_end': cell_x_end,
                    'cell_y_start': cell_y_start,
                    'cell_y_end': cell_y_end
                })
                
                x_offset += cell_width + word_spacing
        
        # Save
        output_path = os.path.join(output_dir, f"{image_id}.png")
        img.save(output_path, format='PNG')
        
        result['success'] = True
        result['output_path'] = output_path
        result['img_width'] = total_width
        result['img_height'] = total_height
        result['baseline_y'] = baseline_y
        result['word_positions'] = word_positions
        
    except Exception as e:
        result['error'] = str(e)
    
    return result

def render_multiword_with_baseline(words, font_path, font_size, output_dir, image_id):
    """Skia-based GPU renderer using Paragraph API for proper HarfBuzz shaping.
    
    Uses CPU raster surface (fast with multiprocessing parallelism).
    Maintains baseline anchoring and BOX-compatible coordinate system.
    Measures actual ink bounds including diacritics for accurate cell sizing.
    """
    # Import skia locally for ProcessPoolExecutor worker compatibility
    try:
        import skia
    except ImportError:
        return {
            'success': False,
            'output_path': None,
            'img_width': 0,
            'img_height': 0,
            'baseline_y': 0,
            'word_positions': [],
            'error': 'Skia not available in worker process'
        }
    
    # ProcessPoolExecutor compatibility: Load config if globals not initialized
    global FONT_SIZE, CELL_PADDING, PADDING_X, PADDING_Y
    if FONT_SIZE is None or CELL_PADDING is None:
        inject_all_config_as_globals()
    
    result = {
        'success': False,
        'output_path': None,
        'img_width': 0,
        'img_height': 0,
        'baseline_y': 0,
        'word_positions': [],
        'error': None
    }
    
    try:
        # Local variables from globals (for ProcessPoolExecutor compatibility)
        cell_padding = CELL_PADDING
        padding_x = PADDING_X
        padding_y = PADDING_Y
        
        # 1. Load font and create typeface
        with open(font_path, 'rb') as f:
            font_data = f.read()
        data = skia.Data.MakeWithCopy(font_data)
        typeface = skia.Typeface.MakeFromData(data)
        
        # 2. Create font collection for paragraph shaping
        font_collection = skia.textlayout.FontCollection()
        font_collection.setDefaultFontManager(skia.FontMgr())
        
        # 3. Measure all words with actual ink bounds (including diacritics)
        # Each word gets independent cell height based on its own ascent/descent
        word_measurements = []
        min_cell_height = int(font_size * 1.5)
        padding_top = cell_padding // 2
        padding_bottom = cell_padding // 2
        
        for word in words:
            # Create paragraph with proper text shaping
            text_style = skia.textlayout.TextStyle()
            text_style.setFontSize(font_size)
            text_style.setFontFamilies([typeface.getFamilyName()])
            text_style.setColor(skia.ColorBLACK)
            
            para_style = skia.textlayout.ParagraphStyle()
            para_style.setTextStyle(text_style)
            
            builder = skia.textlayout.ParagraphBuilder.make(
                para_style, font_collection, skia.Unicodes.ICU.Make()
            )
            builder.addText(word)
            para = builder.Build()
            para.layout(10000.0)  # Large width to prevent wrapping
            
            # Get paragraph metrics
            width = para.MaxIntrinsicWidth
            baseline = para.AlphabeticBaseline
            
            # Measure actual ink bounds by rendering to temporary surface
            # This captures precise bounds of all glyphs including stacked diacritics
            temp_height = 400  # Large buffer for extreme diacritic stacks
            temp_width = int(width) + 40
            temp_baseline_y = 200  # Place baseline at middle, giving space for diacritics above/below
            
            temp_surface = skia.Surface.MakeRaster(
                skia.ImageInfo.Make(
                    temp_width, temp_height,
                    skia.ColorType.kGray_8_ColorType,
                    skia.AlphaType.kOpaque_AlphaType
                )
            )
            temp_canvas = temp_surface.getCanvas()
            temp_canvas.clear(skia.ColorWHITE)
            
            # Render with baseline at known position (temp_baseline_y)
            # para.paint wants top-left corner, so subtract paragraph's internal baseline offset
            para_y = temp_baseline_y - baseline
            para.paint(temp_canvas, 20.0, para_y)
            
            # Find actual ink bounds from rendered pixels
            img_snapshot = temp_surface.makeImageSnapshot()
            img_array = np.array(img_snapshot, copy=False)
            text_rows, text_cols = np.where(img_array < 250)  # Find dark pixels
            
            if len(text_rows) > 0:
                # Calculate ascent (pixels above baseline) and descent (pixels below baseline)
                actual_y_min = text_rows.min()
                actual_y_max = text_rows.max()
                ascent = temp_baseline_y - actual_y_min
                descent = actual_y_max - temp_baseline_y
                
                # Add small safety margin (5% of measured bounds, minimum 3px)
                ascent += max(int(ascent * 0.05), 3)
                descent += max(int(descent * 0.05), 3)
            else:
                # Fallback if no pixels found (shouldn't happen)
                ascent = baseline + 10
                descent = (para.Height - baseline) + 10
            
            # Calculate cell height for this specific word
            cell_content_height = (ascent + padding_top) + (descent + padding_bottom)
            cell_height = max(cell_content_height, min_cell_height)
            cell_baseline_y = ascent + padding_top  # Baseline position from cell top
            
            word_measurements.append({
                'word': word,
                'width': width,
                'ascent': ascent,
                'descent': descent,
                'baseline': baseline,
                'cell_height': cell_height,
                'cell_baseline_y': cell_baseline_y,
                'paragraph': para  # Cache for final rendering
            })
        
        # 4. Calculate cell widths
        word_spacing = int(font_size * 0.4)
        min_cell_width = int(font_size * 1.2)
        
        cell_widths = []
        for measurement in word_measurements:
            cell_width = max(measurement['width'] + (2 * cell_padding), min_cell_width)
            cell_widths.append(int(cell_width))
        
        # 5. Calculate image dimensions
        if WORDS_PER_LINE == 1:
            # Vertical layout: max width, sum of individual row heights
            total_width = int((2 * padding_x) + max(cell_widths))
            cell_heights = [m['cell_height'] for m in word_measurements]
            total_height = int((2 * padding_y) + sum(cell_heights) + (word_spacing * (len(words) - 1)))
            baseline_y = None  # Per-row baseline calculated during rendering
        else:
            # Horizontal layout: sum of widths, max height
            total_width = int((2 * padding_x) + sum(cell_widths) + (word_spacing * (len(words) - 1)))
            max_cell_height = max(m['cell_height'] for m in word_measurements)
            total_height = int((2 * padding_y) + max_cell_height)
            # Use baseline from tallest cell
            tallest = max(word_measurements, key=lambda m: m['cell_height'])
            baseline_y = int(padding_y + tallest['cell_baseline_y'])
        
        # 7. Create rendering surface
        image_info = skia.ImageInfo.Make(
            total_width, total_height,
            skia.ColorType.kGray_8_ColorType,
            skia.AlphaType.kOpaque_AlphaType
        )
        surface = skia.Surface.MakeRaster(image_info)
        if surface is None:
            raise RuntimeError("Failed to create raster surface")
        
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorWHITE)
        
        # 6. Render each word
        if WORDS_PER_LINE == 1:
            # Vertical stacking with per-row heights
            y_offset = padding_y
            word_positions = []
            
            for measurement, cell_width in zip(word_measurements, cell_widths):
                word = measurement['word']
                word_width = measurement['width']
                para = measurement['paragraph']
                para_baseline = measurement['baseline']
                cell_height = measurement['cell_height']
                cell_baseline_y = measurement['cell_baseline_y']
                
                # Cell bounds
                cell_x_start = padding_x
                cell_x_end = padding_x + max(cell_widths)
                cell_y_start = y_offset
                cell_y_end = y_offset + cell_height
                
                # Center word horizontally in cell
                word_x = cell_x_start + (max(cell_widths) - word_width) // 2
                current_baseline_y = y_offset + cell_baseline_y
                
                # Position paragraph so baseline aligns with current_baseline_y
                para_y = current_baseline_y - para_baseline
                para.paint(canvas, float(word_x), float(para_y))
                
                word_positions.append({
                    'word': word,
                    'x_start': int(word_x),
                    'x_end': int(word_x + word_width),
                    'y_baseline': int(current_baseline_y),
                    'cell_x_start': cell_x_start,
                    'cell_x_end': cell_x_end,
                    'cell_y_start': cell_y_start,
                    'cell_y_end': cell_y_end
                })
                
                y_offset += cell_height + word_spacing
        else:
            # Horizontal layout with uniform height (tallest cell)
            x_offset = padding_x
            word_positions = []
            max_cell_height = max(m['cell_height'] for m in word_measurements)
            
            for measurement, cell_width in zip(word_measurements, cell_widths):
                word = measurement['word']
                word_width = measurement['width']
                para = measurement['paragraph']
                para_baseline = measurement['baseline']
                cell_baseline_y = measurement['cell_baseline_y']
                
                # Cell bounds (all rows use max height in horizontal layout)
                cell_x_start = x_offset
                cell_x_end = x_offset + cell_width
                cell_y_start = padding_y
                cell_y_end = padding_y + max_cell_height
                
                # Center word horizontally in cell
                word_x = cell_x_start + (cell_width - word_width) // 2
                
                # Position paragraph so baseline aligns with baseline_y
                para_y = baseline_y - para_baseline
                para.paint(canvas, float(word_x), float(para_y))
                
                word_positions.append({
                    'word': word,
                    'x_start': int(word_x),
                    'x_end': int(word_x + word_width),
                    'y_baseline': baseline_y,
                    'cell_x_start': cell_x_start,
                    'cell_x_end': cell_x_end,
                    'cell_y_start': cell_y_start,
                    'cell_y_end': cell_y_end
                })
                
                x_offset += cell_width + word_spacing
        
        # 9. Export to PNG
        output_path = os.path.join(output_dir, f"{image_id}.png")
        image = surface.makeImageSnapshot()
        png_data = image.encodeToData(skia.EncodedImageFormat.kPNG, 100)
        
        if png_data is None:
            raise RuntimeError("Failed to encode PNG data")
        
        with open(output_path, 'wb') as f:
            f.write(png_data.bytes())
        
        # 10. Return metadata for BOX files
        result['success'] = True
        result['output_path'] = output_path
        result['img_width'] = total_width
        result['img_height'] = total_height
        result['baseline_y'] = baseline_y
        result['word_positions'] = word_positions
        
    except Exception as e:
        result['error'] = str(e)
    
    return result

def generate_box_for_multiword(word_positions, img_width, img_height, output_dir, image_id):
    """Generate BOX file with one entry per word.
    
    Args:
        word_positions: List of dicts with 'word', 'x_start', 'x_end', 'y_baseline'
        img_width: Image width in pixels
        img_height: Image height in pixels
        output_dir: Output directory for BOX file
        image_id: Unique identifier for output file
        
    Returns:
        dict: {'success': bool, 'box_path': str, 'box_count': int, 'error': str}
    """
    result = {
        'success': False,
        'box_path': None,
        'box_count': 0,
        'error': None
    }
    
    try:
        img_path = os.path.join(output_dir, f"{image_id}.png")
        if not os.path.exists(img_path):
            result['error'] = 'missing_image'
            return result
        
        img = Image.open(img_path)
        img_np = np.array(img)
        
        box_lines = []
        
        for pos in word_positions:
            patch = img_np[:, pos['x_start']:pos['x_end']]
            ys, xs = np.nonzero(patch < 250)
            
            if len(xs) == 0 or len(ys) == 0:
                continue
            
            x_min = pos['x_start'] + xs.min()
            x_max = pos['x_start'] + xs.max()
            y_min = ys.min()
            y_max = ys.max()
            
            # Tesseract BOX Y-axis inversion
            box_y_min = img_height - y_max
            box_y_max = img_height - y_min
            
            box_lines.append(f"{pos['word']} {x_min} {box_y_min} {x_max} {box_y_max} 0")
        
        box_path = os.path.join(output_dir, f"{image_id}.box")
        with open(box_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(box_lines))
        
        result['success'] = True
        result['box_path'] = box_path
        result['box_count'] = len(box_lines)
        
    except Exception as e:
        result['error'] = str(e)
    
    return result

def generate_box_for_multiword_cells(word_positions, img_width, img_height, output_dir, image_id, png_path=None):
    """Generate BOX file using cell-based word positions with text detection.
    
    Args:
        word_positions: List of dicts with 'word', 'x_start', 'x_end', 'y_start', 'y_end'
                       OR 'cell_x_start', 'cell_x_end', 'cell_y_start', 'cell_y_end' (will refine)
        img_width: Image width in pixels
        img_height: Image height in pixels
        output_dir: Output directory for BOX file
        image_id: Unique identifier for output file
        png_path: Optional path to PNG for text detection within cells
        
    Returns:
        dict: {'success': bool, 'box_path': str, 'box_count': int, 'error': str}
    """
    result = {
        'success': False,
        'box_path': None,
        'box_count': 0,
        'error': None
    }
    
    try:
        # If png_path provided and word_positions have cell bounds, refine to actual text
        refined_positions = word_positions
        
        if png_path and word_positions and 'cell_x_start' in word_positions[0]:
            # Load image and detect text within cells
            img = Image.open(png_path)
            img_np = np.array(img)
            
            refined_positions = []
            for pos in word_positions:
                # Convert to int (JSON loads as float)
                cell_x_start = int(pos['cell_x_start'])
                cell_x_end = int(pos['cell_x_end'])
                cell_y_start = int(pos['cell_y_start'])
                cell_y_end = int(pos['cell_y_end'])
                
                # Find text pixels within this cell
                cell_region = img_np[cell_y_start:cell_y_end, cell_x_start:cell_x_end]
                text_rows, text_cols = np.nonzero(cell_region < 250)
                
                if len(text_cols) == 0 or len(text_rows) == 0:
                    # No text in this cell - use cell bounds as fallback
                    refined_positions.append({
                        'word': pos['word'],
                        'x_start': cell_x_start,
                        'x_end': cell_x_end,
                        'y_start': cell_y_start,
                        'y_end': cell_y_end
                    })
                    continue
                
                # Get actual text bounding box within cell
                text_x_min = text_cols.min() + cell_x_start
                text_x_max = text_cols.max() + cell_x_start
                text_y_min = text_rows.min() + cell_y_start
                text_y_max = text_rows.max() + cell_y_start
                
                refined_positions.append({
                    'word': pos['word'],
                    'x_start': text_x_min,
                    'x_end': text_x_max,
                    'y_start': text_y_min,
                    'y_end': text_y_max
                })
        
        box_lines = []
        
        for pos in refined_positions:
            # Convert to int (JSON loads as float)
            x_min = int(pos['x_start'])
            x_max = int(pos['x_end'])
            
            # Handle both refined positions (y_start/y_end) and cell positions (cell_y_start/cell_y_end)
            if 'y_start' in pos:
                y_min = int(pos['y_start'])
                y_max = int(pos['y_end'])
            else:
                # Fallback to cell bounds if refinement didn't happen
                y_min = int(pos['cell_y_start'])
                y_max = int(pos['cell_y_end'])
            
            # Tesseract BOX Y-axis inversion (origin at bottom-left)
            box_y_min = int(img_height - y_max)
            box_y_max = int(img_height - y_min)
            
            box_lines.append(f"{pos['word']} {x_min} {box_y_min} {x_max} {box_y_max} 0")
        
        box_path = os.path.join(output_dir, f"{image_id}.box")
        with open(box_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(box_lines))
        
        result['success'] = True
        result['box_path'] = box_path
        result['box_count'] = len(box_lines)
        
    except Exception as e:
        result['error'] = str(e)
    
    return result


# ============================================================================
# WORD LINE CACHING - Build stability cache with parallel consensus testing
# ============================================================================


def ensure_cache_dir():
    """Create cache directory if it doesn't exist."""
    os.makedirs(CACHE_DIR, exist_ok=True)

def get_wordline_hash(words_str, font_path):
    """Generate human-readable cache filename from word line content and font.
    
    Args:
        words_str: Space-separated words string
        font_path: Path to font file
        
    Returns:
        str: Human-readable cache filename using Unicode codepoints
        
    Note:
        Uses Unicode codepoint notation for word line identification, similar to
        main script's get_char_hash(). Format: wordline_U+XXXX_U+XXXX_FontName_80pt.pkl
        Truncates very long word lines to keep filenames manageable.
    """
    # Convert word line to Unicode codepoint representation (first 50 chars max)
    truncated_words = words_str[:50] if len(words_str) > 50 else words_str
    codepoints = "_".join(f"U+{ord(c):04X}" for c in truncated_words.replace(" ", ""))
    
    # Limit codepoint string length to avoid filesystem limits (255 chars on most systems)
    if len(codepoints) > 150:
        # Use hash for very long word lines
        content_hash = hashlib.sha256(words_str.encode('utf-8')).hexdigest()[:16]
        codepoints = f"hash_{content_hash}"
    
    # Extract font name and sanitize for filesystem
    font_name = os.path.splitext(os.path.basename(font_path))[0]
    font_name_safe = font_name.replace(" ", "_").replace("-", "_")
    
    return f"wordline_{codepoints}_{font_name_safe}_{FONT_SIZE}pt.pkl"

def render_wordline_for_cache(font_path, words_str, font_size, output_dir):
    """Render complete word line to numpy array for stability testing.
    
    Args:
        font_path: Path to font file
        words_str: Space-separated words string
        font_size: Font size in points
        output_dir: Temporary output directory
        
    Returns:
        numpy.ndarray or None: Rendered word line image or None if rendering fails
    """
    try:
        words = words_str.split()
        
        # Use existing rendering function
        result = render_multiword_with_baseline(
            words=words,
            font_path=font_path,
            font_size=font_size,
            output_dir=output_dir,
            image_id="temp_cache_test"
        )
        
        if not result['success']:
            return None
        
        # Load rendered image as numpy array
        img = Image.open(result['output_path'])
        img_array = np.array(img)
        
        # Clean up temporary file
        os.remove(result['output_path'])
        
        return img_array
        
    except Exception:
        return None

def test_single_wordline_stability(font_path, words_str, font_size, output_dir):
    """Test single word line stability with consensus testing.
    
    TEMPORARILY DISABLED: Caching shelved due to dimension variability issues.
    Always returns stable=True to allow rendering to proceed.
    
    Args:
        font_path: Path to font file
        words_str: Space-separated words string
        font_size: Font size in points
        output_dir: Temporary output directory
        
    Returns:
        dict: {'stable': bool, 'consensus': float, 'image': np.ndarray or None, 'cached': bool}
    """
    # CACHING TEMPORARILY DISABLED
    # Issue: Image dimension variability causes hash mismatches even with MD5
    # Root cause: Multi-word rendering produces slightly different sizes due to:
    #   - Font hinting variations
    #   - Sub-pixel antialiasing
    #   - Floating-point rounding in width calculations
    # Fix needed: Normalize image dimensions before hashing
    
    # Always return stable to allow rendering
    return {
        'stable': True,
        'consensus': 1.0,
        'image': None,
        'cached': False
    }
    
    # ===== ORIGINAL CACHING CODE (DISABLED) =====
    # ensure_cache_dir()
    # cache_file = os.path.join(CACHE_DIR, get_wordline_hash(words_str, font_path))
    # 
    # # Return existing cache if available
    # if os.path.exists(cache_file):
    #     with open(cache_file, 'rb') as f:
    #         cached_data = pickle.load(f)
    #         return {
    #             'stable': True,
    #             'consensus': 1.0,
    #             'image': cached_data['image'],
    #             'cached': True
    #         }
    # 
    # # Perform stability testing
    # renders = []
    # 
    # for _ in range(STABILITY_TEST_RENDERS):
    #     rendered = render_wordline_for_cache(font_path, words_str, font_size, output_dir)
    #     if rendered is None:
    #         return {'stable': False, 'consensus': 0.0, 'image': None, 'cached': False}
    #     renders.append(rendered)
    # 
    # # Verify consensus stability using MD5 hash comparison (tolerates minor pixel variations)
    # if len(renders) < 2:
    #     return {'stable': False, 'consensus': 0.0, 'image': None, 'cached': False}
    # 
    # # Build hash->render mapping
    # render_hashes = []
    # for render in renders:
    #     if render is not None:
    #         render_hash = hashlib.md5(render.tobytes(), usedforsecurity=False).hexdigest()
    #         render_hashes.append((render_hash, render))
    # 
    # if not render_hashes:
    #     return {'stable': False, 'consensus': 0.0, 'image': None, 'cached': False}
    # 
    # # Find most common hash pattern
    # from collections import Counter
    # hash_counts = Counter(h[0] for h in render_hashes)
    # most_common_hash, count = hash_counts.most_common(1)[0]
    # 
    # # Get consensus render and calculate confidence
    # consensus_render = next(r[1] for r in render_hashes if r[0] == most_common_hash)
    # consensus_ratio = count / len(render_hashes)
    # 
    # is_stable = consensus_ratio >= CONSENSUS_THRESHOLD
    # 
    # if is_stable:
    #     # Cache stable word line
    #     cache_data = {
    #         'image': consensus_render,
    #         'words': words_str,
    #         'consensus': consensus_ratio
    #     }
    #     with open(cache_file, 'wb') as f:
    #         pickle.dump(cache_data, f)
    # 
    # return {
    #     'stable': is_stable,
    #     'consensus': consensus_ratio,
    #     'image': consensus_render if is_stable else None,
    #     'cached': False
    # }

def wordline_cache_main(filtered_corpus_dict, output_dir):
    """Build stability cache for all font×line pairs with per-font parallel processing.
    
    DISABLED: Caching completely skipped - returns empty structure immediately.
    
    Args:
        filtered_corpus_dict: Dict[font_path] = [(line_id, word_line), ...]
        output_dir: Temporary output directory for test renders (unused)
        
    Returns:
        dict: cache_results[font_path][line_id] = {'stable': bool, 'consensus': float, ...}
    """
    # CACHING COMPLETELY DISABLED: Return minimal structure without any processing
    # This avoids iterating through 700k word lines and creating unused pkl files
    cache_results = {}
    
    for font_path in filtered_corpus_dict.keys():
        cache_results[font_path] = {}
    
    return cache_results


# ============================================================================
# IMAGE RENDERING ORCHESTRATION - Parallel PNG generation
# ============================================================================

def image_rendering_main(filtered_corpus_dict, cache_results, output_dir):
    """Render PNG files for all stable cached word lines with parallel processing.
    
    Args:
        filtered_corpus_dict: Dict[font_path] = [(line_id, word_line), ...]
        cache_results: Dict[font_path][line_id] = {'stable': bool, ...}
        output_dir: Output directory for PNG files
        
    Returns:
        dict: {'png_files': [...], 'failed': [...]}
    """
    tqdm.write("\n" + "=" * 70)
    tqdm.write("IMAGE RENDERING")
    tqdm.write("=" * 70)

    log_stderr("[INFO] Image rendering started\n")
    

    # Display renderer info - Skia is default when available
    renderer_name = "Skia GPU" if SKIA_AVAILABLE else "PIL"
    tqdm.write(f"   Using renderer: {renderer_name}")
    log_stderr(f"[INFO] Renderer: {renderer_name}\n")
    
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Build task list: render all word lines (caching disabled)
    all_tasks = []
    for font_path, corpus in filtered_corpus_dict.items():
        font_name = Path(font_path).stem
        for line_id, word_line in corpus:
            all_tasks.append({
                'font_path': font_path,
                'font_name': font_name,
                'line_id': line_id,
                'word_line': word_line
            })

    tqdm.write(f"📊 Rendering {len(all_tasks):,} word lines to PNG...")
    log_stderr(f"[INFO] Task count: {len(all_tasks):,} word lines across {len(filtered_corpus_dict)} fonts\n")
    

    png_files = []
    failed_tasks = []
    word_positions_map = {}  # Store word_positions for each image: {image_id: word_positions}
    
    max_workers = max(1, multiprocessing.cpu_count() - 1)
    log_stderr(f"[INFO] Parallel workers: {max_workers} CPUs\n")
    
    
    # Track start time and rate samples for statistics
    start_time = time.time()
    rate_samples = []  # Rolling window of rate samples
    max_rate_samples = 100  # Keep last 100 samples for smoothing
    
    executor = ProcessPoolExecutor(max_workers=max_workers)
    _active_executors.append(executor)
    
    try:
        with executor as exec:
            progress = tqdm(
                total=len(all_tasks),
                desc="PNG rendering",
                unit="img",
                position=0,
                leave=True,
                dynamic_ncols=True,
                colour="cyan",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{rate_fmt}{postfix}]"
            )
            
            # Submit all rendering tasks in parallel - Skia is default when available
            render_func = render_multiword_with_baseline if SKIA_AVAILABLE else render_multiword_with_baseline_pil
            
            future_to_task = {
                exec.submit(
                    render_func,
                    task['word_line'].split(),
                    task['font_path'],
                    FONT_SIZE,
                    output_dir,
                    f"{task['line_id']}_{task['font_name']}"
                ): task
                for task in all_tasks
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                
                try:
                    result = future.result()
                    
                    if result['success']:
                        png_files.append(result['output_path'])
                        # Store word_positions for this image
                        image_id = f"{task['line_id']}_{task['font_name']}"
                        word_positions_map[image_id] = result.get('word_positions', [])
                    else:
                        failed_tasks.append((task, result.get('error', 'Unknown')))
                        # Log rendering failure details
                        if len(failed_tasks) <= 10:  # Log first 10 failures only
                            log_stderr(f"[WARNING] Rendering failed: {task['font_name']} {task['line_id']}\n")
                            log_stderr(f"[WARNING]   Error: {result.get('error', 'Unknown')}\n")
                            
                        
                except Exception as e:
                    failed_tasks.append((task, str(e)))
                    if len(failed_tasks) <= 10:
                        log_stderr(f"[ERROR] Rendering exception: {task['font_name']} {task['line_id']}\n")
                        log_stderr(f"[ERROR]   Exception: {str(e)}\n")
                        
                
                progress.update(1)
                
                # Calculate rate statistics with rolling window
                elapsed = time.time() - start_time
                completed = len(png_files) + len(failed_tasks)
                
                if completed > 0 and elapsed > 0:
                    current_rate = completed / elapsed
                    rate_samples.append(current_rate)
                    
                    # Keep only last N samples for rolling statistics
                    if len(rate_samples) > max_rate_samples:
                        rate_samples.pop(0)
                    
                    # Calculate median and average from samples
                    if len(rate_samples) >= 10:  # Only show stats after 10 samples
                        avg_rate = sum(rate_samples) / len(rate_samples)
                        sorted_samples = sorted(rate_samples)
                        median_rate = sorted_samples[len(sorted_samples) // 2]
                        
                        # Calculate remaining time
                        remaining_items = len(all_tasks) - completed
                        remaining_time = remaining_items / avg_rate if avg_rate > 0 else 0
                        
                        # Format elapsed time
                        elapsed_h = int(elapsed // 3600)
                        elapsed_m = int((elapsed % 3600) // 60)
                        elapsed_s = int(elapsed % 60)
                        
                        # Format remaining time
                        remaining_h = int(remaining_time // 3600)
                        remaining_m = int((remaining_time % 3600) // 60)
                        remaining_s = int(remaining_time % 60)
                        
                        postfix_dict = {
                            'elapsed': f'{elapsed_h}h{elapsed_m:02d}m{elapsed_s:02d}s',
                            'remaining': f'{remaining_h}h{remaining_m:02d}m{remaining_s:02d}s',
                            'avg': f'{avg_rate:.1f}img/s',
                            'med': f'{median_rate:.1f}img/s',
                            'failed': len(failed_tasks)
                        }
                    else:
                        postfix_dict = {'failed': len(failed_tasks)}
                    
                    progress.set_postfix(postfix_dict)
            
            progress.close()
    finally:
        _active_executors.remove(executor)
    
    # Print summary
    tqdm.write(f"\n✅ Image rendering complete:")
    tqdm.write(f"   PNG files: {len(png_files):,}")
    tqdm.write(f"   Failed: {len(failed_tasks):,}")
    
    log_stderr(f"[INFO] Image rendering complete:\n")
    log_stderr(f"[INFO]   Success: {len(png_files):,} PNG files\n")
    log_stderr(f"[INFO]   Failed: {len(failed_tasks):,} tasks\n")
    
    # Log failure breakdown by error type
    if failed_tasks:
        error_counts = {}
        for task, error in failed_tasks:
            error_counts[error] = error_counts.get(error, 0) + 1
        
        # Print to terminal for standalone mode
        tqdm.write(f"\n❌ Rendering Failure Breakdown:")
        for error_msg, count in sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            tqdm.write(f"{INDENT_L2}{count:,}x: {error_msg}")
        
        tqdm.write(f"\n{INDENT_L2}First 5 failed tasks:")
        for task, error in failed_tasks[:5]:
            # Extract task description (font+line_id)
            task_desc = str(task) if len(str(task)) < 80 else str(task)[:77] + "..."
            tqdm.write(f"{INDENT_L2}  {task_desc}: {error}")
        
        # Log to stderr for subprocess mode
        log_stderr("[WARNING] Rendering failure breakdown:\n")
        for error_msg, count in sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            log_stderr(f"[WARNING]   {count:,}x: {error_msg}\n")
    
    
    # Save word positions to JSON files (one per font)
    save_word_positions_to_json(word_positions_map, output_dir, filtered_corpus_dict)
    
    return {
        'png_files': png_files,
        'failed': failed_tasks,
        'word_positions_map': word_positions_map
    }

def save_word_positions_to_json(word_positions_map, output_dir, filtered_corpus_dict):
    """Save word positions to JSON files (one per font) for BOX regeneration.
    
    Args:
        word_positions_map: Dict[image_id] = word_positions list
        output_dir: Output directory
        filtered_corpus_dict: Dict[font_path] = corpus (used to get font names)
    """
    import json
    
    # Group word positions by font
    positions_by_font = {}
    for font_path in filtered_corpus_dict.keys():
        font_name = Path(font_path).stem
        positions_by_font[font_name] = {}
    
    # Populate positions by font
    for image_id, positions in word_positions_map.items():
        # image_id format: "synthetic_000001_Andika-Regular"
        # Extract font name from image_id
        parts = image_id.rsplit('_', 1)
        if len(parts) == 2:
            font_name = parts[1]
            if font_name in positions_by_font:
                positions_by_font[font_name][image_id] = positions
    
    # Save one JSON per font
    print(f"\n💾 Saving word positions to JSON files...")
    log_stderr("[INFO] Saving word positions to JSON files...\n")
    
    
    for font_name, positions in positions_by_font.items():
        if positions:  # Only save if font has data
            json_path = os.path.join(output_dir, f"word_positions_{font_name}.json")
            file_size_mb = 0
            try:
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(positions, f, indent=2)
                file_size_mb = os.path.getsize(json_path) / (1024 * 1024)
                print(f"{INDENT_L2}Saved: {json_path} ({len(positions):,} images)")
                log_stderr(f"[INFO] Saved word positions: {font_name}\n")
                log_stderr(f"[DEBUG]   Path: {json_path}\n")
                log_stderr(f"[DEBUG]   Images: {len(positions):,}\n")
                log_stderr(f"[DEBUG]   Size: {file_size_mb:.2f} MB\n")
                
            except Exception as e:
                log_stderr(f"[ERROR] Failed to save word positions for {font_name}: {str(e)}\n")

def load_word_positions_from_json(output_dir):
    """Load word positions from JSON files for BOX regeneration.
    
    Args:
        output_dir: Directory containing word_positions_*.json files
        
    Returns:
        dict: word_positions_map[image_id] = word_positions list
    """
    import json
    
    word_positions_map = {}
    json_files = list(Path(output_dir).glob("word_positions_*.json"))
    
    if not json_files:
        return word_positions_map
    
    print(f"\n📂 Loading word positions from {len(json_files)} JSON files...")
    for json_path in json_files:
        with open(json_path, 'r', encoding='utf-8') as f:
            font_positions = json.load(f)
            word_positions_map.update(font_positions)
        print(f"{INDENT_L2}Loaded: {json_path.name} ({len(font_positions):,} images)")
    
    print(f"✅ Total images with word positions: {len(word_positions_map):,}")
    return word_positions_map


# ============================================================================
# BOX GENERATION ORCHESTRATION - Parallel BOX file creation
# ============================================================================

def box_generation_main(png_files, output_dir, word_positions_map):
    """Generate BOX files for all PNG images with parallel processing.
    
    Args:
        png_files: List of PNG file paths
        output_dir: Output directory (same as PNG files)
        word_positions_map: Dict[image_id] = word_positions list from rendering
                           (None or empty = load from JSON files)
        
    Returns:
        dict: {'box_files': [...], 'failed': [...]}
    """
    print(f"{INDENT_L1}\n" + "=" * 70)
    print(f"{INDENT_L1}BOX FILE GENERATION")
    print(f"{INDENT_L1}=" * 70)
    
    log_stderr("[INFO] BOX file generation started\n")
    
    
    # Load word positions from JSON if not provided
    if not word_positions_map:
        log_stderr("[INFO] Loading word positions from JSON files...\n")
        
        word_positions_map = load_word_positions_from_json(output_dir)
        
        if not word_positions_map:
            print(f"{INDENT_L1}❌ No word positions found. Cannot generate BOX files.")
            print(f"{INDENT_L2}Either run full pipeline or ensure word_positions_*.json files exist.")
            log_stderr("[ERROR] No word positions found - cannot generate BOX files\n")
            log_stderr("[ERROR] Either run full pipeline or ensure word_positions_*.json files exist\n")
            
            return {'box_files': [], 'failed': []}
    
    print(f"\n📊 BOX Generation Stats:")
    print(f"{INDENT_L2}Total PNG files: {len(png_files):,}")
    print(f"{INDENT_L2}Word positions available: {len(word_positions_map):,}")
    
    log_stderr("[INFO] BOX generation stats:\n")
    log_stderr(f"[INFO]   Total PNG files: {len(png_files):,}\n")
    log_stderr(f"[INFO]   Word positions available: {len(word_positions_map):,}\n")
    
    
    # DEBUG: Show sample image IDs to verify format
    if word_positions_map:
        sample_ids = list(word_positions_map.keys())[:3]
        print(f"{INDENT_L1}📄  Sample position IDs: {sample_ids}")
        log_stderr(f"[DEBUG] Sample position IDs: {sample_ids}\n")
    if png_files:
        sample_pngs = [Path(p).stem for p in png_files[:3]]
        print(f"{INDENT_L2}Sample PNG stems: {sample_pngs}")
        log_stderr(f"[DEBUG] Sample PNG stems: {sample_pngs}\n")
    
    
    # DEBUG: Show mismatch if any
    if len(word_positions_map) < len(png_files):
        missing_count = len(png_files) - len(word_positions_map)
        print(f"{INDENT_L2}⚠️  WARNING: {missing_count:,} PNG files missing word position data")
        print(f"{INDENT_L2}    These files will FAIL with 'No word position data found'")
        log_stderr(f"[WARNING] {missing_count:,} PNG files missing word position data\n")
        log_stderr("[WARNING] These files will fail with 'No word position data found'\n")
        
    
    print(f"\n📊 Generating BOX files for {len(png_files):,} images...")
    log_stderr(f"[INFO] Generating BOX files for {len(png_files):,} images\n")
    
    
    box_files = []
    failed_tasks = []
    
    max_workers = max(1, multiprocessing.cpu_count() - 1)
    
    # Track stats for live display
    start_time = time.time()
    rate_samples = []
    max_rate_samples = 100
    
    executor = ProcessPoolExecutor(max_workers=max_workers)
    _active_executors.append(executor)
    
    try:
        progress = tqdm(
            total=len(png_files),
            desc="BOX generation",
            unit="box",
            position=0,
            leave=True,
            dynamic_ncols=True,
            colour="blue",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{rate_fmt}{postfix}]"
        )
        
        # PURE STREAMING: Submit tasks on-demand as workers complete
        png_iter = iter(png_files)
        active_futures = {}
        
        # Helper function to submit next task
        def submit_next_task():
                """Submit next PNG task if available. Returns True if submitted, False if no more tasks."""
                try:
                    png_path = next(png_iter)
                    image_id = Path(png_path).stem
                    word_positions = word_positions_map.get(image_id, [])
                    
                    if not word_positions:
                        failed_tasks.append((png_path, "No word position data found"))
                        progress.update(1)
                        return submit_next_task()  # Try next task immediately
                    
                    # Load image dimensions (fast, ~0.1ms)
                    try:
                        img = Image.open(png_path)
                        img_width, img_height = img.size
                        img.close()
                        
                        future = executor.submit(
                            generate_box_for_multiword_cells,
                            word_positions,
                            img_width,
                            img_height,
                            output_dir,
                            image_id,
                            png_path
                        )
                        active_futures[future] = png_path
                        return True
                            
                    except Exception as e:
                        failed_tasks.append((png_path, f"Image load error: {str(e)}"))
                        progress.update(1)
                        return submit_next_task()  # Try next task immediately
                        
                except StopIteration:
                    return False  # No more tasks
        
        # Fill worker queue initially
        for _ in range(max_workers * 2):
            if not submit_next_task():
                break
        
        # Process results as they complete, immediately submit replacement tasks
        while active_futures:
            done, _ = futures_wait(active_futures.keys(), return_when=FIRST_COMPLETED)
            
            for future in done:
                png_path = active_futures.pop(future)
                
                # Process result
                try:
                    result = future.result()
                    
                    if result['success']:
                        box_files.append(result['box_path'])
                        
                        # Track rate statistics
                        elapsed = time.time() - start_time
                        if elapsed > 0:
                            current_rate = len(box_files) / elapsed
                            rate_samples.append(current_rate)
                            if len(rate_samples) > max_rate_samples:
                                rate_samples.pop(0)
                    else:
                        failed_tasks.append((png_path, result.get('error', 'Unknown')))
                        
                except Exception as e:
                    failed_tasks.append((png_path, str(e)))
                
                # Update progress
                progress.update(1)
                if rate_samples:
                    avg_rate = sum(rate_samples) / len(rate_samples)
                    progress.set_postfix({
                        'boxes': len(box_files),
                        'failed': len(failed_tasks),
                        'avg': f"{avg_rate:.1f}box/s"
                    })
                else:
                    progress.set_postfix({'boxes': len(box_files), 'failed': len(failed_tasks)})
                
                # Submit replacement task immediately to keep workers busy
                submit_next_task()
        
        progress.close()
    finally:
        executor.shutdown(wait=True)
        _active_executors.remove(executor)
    
    # Print summary
    print(f"\n✅ BOX generation complete:")
    print(f"{INDENT_L2}BOX files: {len(box_files):,}")
    print(f"{INDENT_L2}Failed: {len(failed_tasks):,}")
    
    log_stderr("[INFO] BOX generation complete:\n")
    log_stderr(f"[INFO]   Success: {len(box_files):,} BOX files\n")
    log_stderr(f"[INFO]   Failed: {len(failed_tasks):,} tasks\n")
    
    
    # Show detailed failure breakdown if any failures occurred
    if failed_tasks:
        # Count failures by error type
        error_counts = {}
        for _, error in failed_tasks:
            error_counts[error] = error_counts.get(error, 0) + 1
        
        print(f"\n❌ BOX Generation Failure Breakdown:")
        log_stderr("[WARNING] BOX generation failure breakdown:\n")
        for error_msg, count in sorted(error_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"{INDENT_L2}{count:,}x: {error_msg}")
            log_stderr(f"[WARNING]   {count:,}x: {error_msg}\n")
        
        print(f"\n{INDENT_L2}First 5 failed files:")
        log_stderr("[WARNING] First 5 failed files:\n")
        for png_path, error in failed_tasks[:5]:
            print(f"{INDENT_L2}  {Path(png_path).name}: {error}")
            log_stderr(f"[WARNING]   {Path(png_path).name}: {error}\n")
        
    
    return {
        'box_files': box_files,
        'failed': failed_tasks
    }


# ============================================================================
# CORPUS VALIDATION - Verify no excluded characters made it through filtering
# ============================================================================

def validate_corpus_against_exclusions(filtered_corpus_dict, exclusions_data):
    """Validate that no excluded characters appear in font-specific corpora.
    
    Args:
        filtered_corpus_dict: Dict[font_path] = [(line_id, word_line), ...]
        exclusions_data: Dict mapping font_name to [(category, excluded_chars), ...]
        
    Returns:
        dict: {'success': bool, 'violations': dict, 'total_fonts': int, 'failed_fonts': int}
    """
    log_stderr("[INFO] Corpus validation started\n")
    log_stderr(f"[INFO] Validating {len(filtered_corpus_dict)} font-specific corpora\n")
    
    
    print(f"🔍 Validating {len(filtered_corpus_dict)} font-specific corpora...")
    
    all_violations = {}
    
    print(f"🔍 Validating {len(filtered_corpus_dict)} font-specific corpora...")
    
    for font_path, corpus in filtered_corpus_dict.items():
        font_name = Path(font_path).stem
        font_name_stem = font_name.lower()
        
        # Try to find matching exclusions with fuzzy matching (case-insensitive, normalize hyphens)
        font_name_normalized = font_name_stem.replace('-', '').replace('_', '').replace(' ', '')
        
        matching_exclusions = None
        matched_key = None
        for excl_key in exclusions_data.keys():
            excl_normalized = excl_key.lower().replace('-', '').replace('_', '').replace(' ', '')
            if excl_normalized == font_name_normalized:
                matching_exclusions = exclusions_data[excl_key]
                matched_key = excl_key
                break
        
        if not matching_exclusions:
            log_stderr(f"[WARNING] Font '{font_name}': No exclusions found, skipping validation\n")
            
            continue
        
        # Build excluded characters set (strip placeholder ◌ from combining diacritics)
        excluded_chars = set()
        for category_name, chars_str in matching_exclusions:
            chars_cleaned = chars_str.replace('◌', '')
            excluded_chars.update(chars_cleaned.split())
        
        # Build corpus text from all word lines
        corpus_text = ' '.join(word_line for line_id, word_line in corpus)
        
        # Find violations
        violations = []
        for char in excluded_chars:
            if char in corpus_text:
                count = corpus_text.count(char)
                violations.append((char, count))
        
        log_stderr(f"[DEBUG] Validating font '{font_name}' (matched to '{matched_key}')\n")
        log_stderr(f"[DEBUG]   Excluded characters: {len(excluded_chars)}\n")
        
        
        if violations:
            violations.sort(key=lambda x: x[1], reverse=True)
            print(f"{INDENT_L2}❌ {font_name}: {len(violations)} VIOLATIONS!")
            log_stderr(f"[CRITICAL] Font '{font_name}': {len(violations)} VIOLATIONS found!\n")
            for char, count in violations[:5]:
                print(f"{INDENT_L3}{char!r} U+{ord(char):04X}: {count} occurrences")
                log_stderr(f"[CRITICAL]   {char!r} U+{ord(char):04X}: {count} occurrences\n")
            all_violations[font_name] = violations
            
        else:
            log_stderr(f"[DEBUG] Font '{font_name}': No violations\n")
            
    
    success = len(all_violations) == 0
    
    log_stderr(f"[INFO] Validation summary: {len(all_violations)}/{len(filtered_corpus_dict)} fonts have violations\n")
    
    
    if all_violations:
        print(f"❌ VALIDATION FAILED: {len(all_violations)}/{len(filtered_corpus_dict)} fonts have violations")
        log_stderr("[CRITICAL] EXCLUSION FILTERING FAILED - EXCLUDED CHARACTERS IN CORPUS\n")
        log_stderr("[CRITICAL] Pipeline cannot continue - fix filtering logic\n")
        
    else:
        print(f"✅ VALIDATION SUCCESS: All {len(filtered_corpus_dict)} fonts validated - no violations")
        log_stderr("[INFO] ALL EXCLUSIONS VALIDATED - CORPUS READY FOR RENDERING\n")
        
    
    return {
        'success': success,
        'violations': all_violations,
        'total_fonts': len(filtered_corpus_dict),
        'failed_fonts': len(all_violations)
    }

# ============================================================================
# CORPUS EXPORT - Save corpus data to disk
# ============================================================================

def export_base_corpus(base_corpus, output_dir):
    """Export base corpus to Python file with tuples.
    
    Args:
        base_corpus: List of (line_id, word_line) tuples
        output_dir: Output directory for corpus file
        
    Returns:
        str: Path to exported corpus file
    """
    os.makedirs(output_dir, exist_ok=True)
    corpus_path = os.path.join(output_dir, "synthetic_corpus_base.py")
    
    with open(corpus_path, 'w', encoding='utf-8') as f:
        f.write("# -*- coding: utf-8 -*-\n")
        f.write("# Base synthetic corpus for IPA training\n\n")
        f.write("corpus = [\n")
        for line_id, word_line in base_corpus:
            # Escape quotes and backslashes in word_line
            escaped_line = word_line.replace('\\', '\\\\').replace("'", "\\'")
            f.write(f"    ('{line_id}', '{escaped_line}'),\n")
        f.write("]\n")
    
    print(f"{INDENT_L2}✅ Base corpus exported: {corpus_path}")
    return corpus_path

def export_filtered_corpus(filtered_corpus_dict, output_dir):
    """Export font-specific filtered corpora to separate Python files.
    
    Args:
        filtered_corpus_dict: Dict[font_path] = [(line_id, word_line), ...]
        output_dir: Output directory for corpus files
        
    Returns:
        list: Paths to exported corpus files
    """
    corpus_files = []
    
    for font_path, corpus in filtered_corpus_dict.items():
        font_name = Path(font_path).stem
        corpus_path = os.path.join(output_dir, f"synthetic_corpus_{font_name}.py")
        
        with open(corpus_path, 'w', encoding='utf-8') as f:
            f.write("# -*- coding: utf-8 -*-\n")
            f.write(f"# Font-specific corpus for {font_name}\n\n")
            f.write("corpus = [\n")
            for line_id, word_line in corpus:
                # Escape quotes and backslashes in word_line
                escaped_line = word_line.replace('\\', '\\\\').replace("'", "\\'")
                f.write(f"    ('{line_id}', '{escaped_line}'),\n")
            f.write("]\n")
        
        corpus_files.append(corpus_path)
        log_stderr(f"[DEBUG] Exported: {font_name} → {corpus_path}\n")
        
    
    return corpus_files

def corpus_export_main(base_corpus, filtered_corpus_dict, output_dir):
    """Export all corpus data to disk.
    
    Args:
        base_corpus: List of (line_id, word_line) tuples
        filtered_corpus_dict: Dict[font_path] = [(line_id, word_line), ...]
        output_dir: Output directory for corpus files
        
    Returns:
        dict: {'base_corpus_path': str, 'filtered_corpus_paths': [...]}
    """
    
    log_stderr("[INFO] Corpus export started\n")
    log_stderr(f"[INFO] Export directory: {output_dir}\n")
    
    
    # Export base corpus
    log_stderr("[INFO] Exporting base corpus...\n")
    
    base_path = export_base_corpus(base_corpus, output_dir)
    
    # Export filtered corpora
    log_stderr(f"[INFO] Exporting {len(filtered_corpus_dict)} font-specific corpora...\n")
    
    filtered_paths = export_filtered_corpus(filtered_corpus_dict, output_dir)
    
    log_stderr("[INFO] Corpus export complete:\n")
    log_stderr(f"[INFO]   Base corpus: 1 file\n")
    log_stderr(f"[INFO]   Filtered corpora: {len(filtered_paths)} files\n")    
    return {
        'base_corpus_path': base_path,
        'filtered_corpus_paths': filtered_paths
    }


# ============================================================================
# MAIN PIPELINE - Orchestrate complete synthetic training data generation
# ============================================================================

def main():
    """Main pipeline orchestration - execute all stages in sequence."""
    import argparse
    
    # Write debug header to stderr for captured logging
    log_stderr("=" * 70 + "\n")
    log_stderr("SYNTHETIC WORD PIPELINE EXECUTION START\n")
    log_stderr("=" * 70 + "\n")
    
    
    parser = argparse.ArgumentParser(description="Unified Synthetic IPA Training Pipeline")
    parser.add_argument('--num-lines', type=int, default=DEFAULT_NUM_IMAGES_PER_FONT, 
                       help=f'Number of images to generate per font (default: {DEFAULT_NUM_IMAGES_PER_FONT})')
    parser.add_argument('--output-dir', type=str, 
                       help='Output directory (uses config value if not specified)')
    parser.add_argument('--export-corpus', action='store_true',
                       help='Export corpus text files to output directory')
    parser.add_argument('--regenerate-box-only', action='store_true',
                       help='Only regenerate BOX files from existing PNGs and word_positions_*.json files')
    
    args = parser.parse_args()
    
    # Log args to stderr
    log_stderr(f"Arguments: num_lines={args.num_lines}, output_dir={args.output_dir}, "
                     f"export_corpus={args.export_corpus}, regenerate_box_only={args.regenerate_box_only}\n")
    
    
    print(f"{INDENT_L1}=" * 70)
    print(f"{INDENT_L1}UNIFIED SYNTHETIC IPA TRAINING PIPELINE")
    print(f"{INDENT_L1}=" * 70)
    
    log_stderr("[INFO] ========================================\n")
    log_stderr("[INFO] UNIFIED SYNTHETIC IPA TRAINING PIPELINE\n")
    log_stderr("[INFO] ========================================\n")
    
    
    # Display renderer status - Skia is default when available
    if SKIA_AVAILABLE:
        print(f"🎨 Renderer: Skia GPU (ENABLED)")
        log_stderr("[INFO] Renderer: Skia GPU (ENABLED)\n")
    else:
        print(f"🎨 Renderer: PIL (Skia not available)")
        log_stderr("[WARNING] Renderer: PIL (Skia not available)\n")
    
    
    try:
        # Stage 1: Configuration
        log_stderr("[INFO] Stage 1: Configuration loading\n")
        
        config_data = inject_all_config_as_globals()
        output_dir = args.output_dir if args.output_dir else config_data['startup']['output_dir']
        log_stderr(f"[INFO] Output directory: {output_dir}\n")
        
        
        # Report configuration (main process only - workers load silently)
        print(f"✅ Configuration loaded:")
        print(f"{INDENT_L2}Font size: {FONT_SIZE}pt")
        print(f"{INDENT_L2}DPI: {IMG_DPI}")
        print(f"{INDENT_L2}Padding X: {PADDING_X}px")
        print(f"{INDENT_L2}Padding Y: {PADDING_Y}px")
        print(f"{INDENT_L2}Cell padding: {CELL_PADDING}px")
        print(f"{INDENT_L2}Stability test renders: {STABILITY_TEST_RENDERS}")
        print(f"{INDENT_L2}Consensus threshold: {CONSENSUS_THRESHOLD}")
        print(f"{INDENT_L2}Cache directory: {CACHE_DIR}")
        print(f"{INDENT_L2}Fonts directory: {FONTS_DIR}")
        
        # BOX-only regeneration mode
        if args.regenerate_box_only:
            print(f"{INDENT_L1}\n🔄 BOX FILE REGENERATION MODE")
            print(f"{INDENT_L1}=" * 70)
            log_stderr("[INFO] ========================================\n")
            log_stderr("[INFO] BOX FILE REGENERATION MODE\n")
            log_stderr("[INFO] ========================================\n")
            
            
            # Find all PNG files in output directory
            png_files = sorted(Path(output_dir).glob("*.png"))
            
            if not png_files:
                print(f"❌ No PNG files found in {output_dir}")
                log_stderr(f"[ERROR] No PNG files found in {output_dir}\n")
                
                return 1
            
            print(f"Found {len(png_files):,} PNG files")
            
            # Filter to only synthetic files (box files only for synthetic_* files)
            synthetic_png_files = [p for p in png_files if Path(p).stem.startswith('synthetic_')]
            print(f"Filtered to {len(synthetic_png_files):,} synthetic_* PNG files for box generation")
            
            # Load word positions from JSON files
            box_results = box_generation_main(
                [str(p) for p in synthetic_png_files],
                output_dir,
                None  # Will trigger JSON loading
            )
            
            print(f"{INDENT_L1}\n" + "=" * 70)
            print(f"{INDENT_L1}✅ BOX REGENERATION COMPLETE")
            print(f"{INDENT_L1}=" * 70)
            print(f"BOX files: {len(box_results['box_files']):,}")
            print(f"Failed: {len(box_results['failed']):,}")
            print(f"Output directory: {output_dir}")
            
            return 0
        
        # Full pipeline mode
        # Stage 2: Font Discovery
        log_stderr("[INFO] Stage 2: Font discovery\n")
        
        fonts = font_discovery_main()
        if not fonts:
            print(f"{INDENT_L1}\n❌ No fonts discovered - cannot continue")
            log_stderr("[ERROR] No fonts discovered - pipeline aborted\n")
            
            return 1
        
        # Stage 3: Font Exclusions
        log_stderr("[INFO] Stage 3: Font exclusions generation\n")
        
        exclusions_data = font_exclusions_main()
        
        # Stage 4: Corpus Generation
        log_stderr("[INFO] Stage 4: Corpus generation\n")
        
        base_corpus = corpus_generation_main(num_lines=args.num_lines)
        
        # Stage 5: Corpus Preparation (filtering, export, validation)
        print(f"{INDENT_L1}\n" + "=" * 70)
        print(f"{INDENT_L1}CORPUS PREPARATION")
        print(f"{INDENT_L1}=" * 70)
        log_stderr("[INFO] Stage 5: Corpus preparation\n")
        
        print(f"🔄 Filtering corpus for {len(fonts)} fonts...")
        filtered_corpus_dict = corpus_filtering_main(base_corpus, fonts, exclusions_data)
        print(f"✅ Corpus filtering complete")
        
        print(f"📂 Exporting corpus files to: {output_dir}")
        corpus_export_main(base_corpus, filtered_corpus_dict, output_dir)
        print(f"{INDENT_L2}✅ Base corpus exported: {os.path.join(output_dir, 'synthetic_corpus_base.py')}")
        print(f"✅ Exported {len(filtered_corpus_dict)} filtered corpora")
        
        validation_result = validate_corpus_against_exclusions(filtered_corpus_dict, exclusions_data)
        
        if not validation_result['success']:
            print(f"{INDENT_L1}\n" + "=" * 70)
            print(f"{INDENT_L1}❌ PIPELINE ABORTED - CORPUS VALIDATION FAILED")
            print(f"{INDENT_L1}=" * 70)
            print(f"Excluded characters found in {validation_result['failed_fonts']} font corpora")
            print(f"{INDENT_L1}Fix corpus filtering logic before attempting image rendering")
            print(f"{INDENT_L1}\nViolations:")
            log_stderr("[CRITICAL] ========================================\n")
            log_stderr("[CRITICAL] PIPELINE ABORTED - CORPUS VALIDATION FAILED\n")
            log_stderr("[CRITICAL] ========================================\n")
            log_stderr(f"[CRITICAL] Excluded characters found in {validation_result['failed_fonts']} font corpora\n")
            
            for font_name, violations in validation_result['violations'].items():
                print(f"\n{INDENT_L2}{font_name}:")
                for char, count in violations[:10]:
                    print(f"{INDENT_L3}{char!r} U+{ord(char):04X}: {count} occurrences")
            return 1
        
        # Stage 6: Word Line Caching
        log_stderr("[INFO] Stage 6: Word line caching (disabled)\n")
        
        cache_results = wordline_cache_main(filtered_corpus_dict, output_dir)
        
        # Stage 7: Image Rendering
        log_stderr("[INFO] Stage 7: Image rendering\n")
        
        render_results = image_rendering_main(filtered_corpus_dict, cache_results, output_dir)
        
        # Stage 8: BOX Generation (only for synthetic_* files)
        log_stderr("[INFO] Stage 8: BOX file generation\n")
        
        # Filter to only synthetic files - confusables and other categories don't need box files
        synthetic_png_files = [p for p in render_results['png_files'] if Path(p).stem.startswith('synthetic_')]
        print(f"\nFiltered to {len(synthetic_png_files):,} synthetic_* PNG files for box generation (out of {len(render_results['png_files']):,} total)")
        log_stderr(f"[INFO] Filtered to {len(synthetic_png_files):,} synthetic PNG files (out of {len(render_results['png_files']):,} total)\n")
        
        
        box_results = box_generation_main(
            synthetic_png_files, 
            output_dir, 
            render_results['word_positions_map']
        )
        
        # Final Summary
        print(f"{INDENT_L1}\n" + "=" * 70)
        print(f"{INDENT_L1}✅ PIPELINE COMPLETE")
        print(f"{INDENT_L1}=" * 70)
        print(f"PNG files: {len(render_results['png_files']):,}")
        print(f"BOX files: {len(box_results['box_files']):,}")
        print(f"Output directory: {output_dir}")
        
        log_stderr("[INFO] ========================================\n")
        log_stderr("[INFO] ✅ PIPELINE COMPLETE\n")
        log_stderr("[INFO] ========================================\n")
        log_stderr(f"[INFO] PNG files: {len(render_results['png_files']):,}\n")
        log_stderr(f"[INFO] BOX files: {len(box_results['box_files']):,}\n")
        log_stderr(f"[INFO] Output directory: {output_dir}\n")
        
        
        return 0
        
    except KeyboardInterrupt:
        print(f"{INDENT_L1}\n\n⚠️ Pipeline interrupted by user (Ctrl+C)")
        print(f"{INDENT_L1}Cleaning up worker processes...")
        log_stderr("[WARNING] Pipeline interrupted by user (Ctrl+C)\n")
        log_stderr("[INFO] Cleaning up worker processes...\n")
        
        _cleanup_executors()
        return 130  # Standard exit code for SIGINT
        
    except Exception as e:
        print(f"\n❌ Pipeline error: {str(e)}")
        import traceback
        traceback.print_exc()
        log_stderr(f"[ERROR] Pipeline error: {str(e)}\n")
        log_stderr("[ERROR] Traceback:\n")
        for line in traceback.format_exc().split('\n'):
            if line:
                log_stderr(f"[ERROR]   {line}\n")
        
        _cleanup_executors()
        return 1

if __name__ == '__main__':
    # Critical for macOS: Set multiprocessing start method to 'spawn' to prevent fork issues
    multiprocessing.set_start_method('spawn', force=True)
    
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print(f"{INDENT_L1}\n⚠️ Interrupted")
        _cleanup_executors()
        sys.exit(130)

