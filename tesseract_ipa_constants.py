#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from shutil import which as shutil_which


# =======================================================================
# ==================== DEFAULT CONSTANT VALUES ====================
# =======================================================================


# ==================== CORE APPLICATION CONSTANTS ====================
# Project Information
LANG_CODE = "ipa"
BASE_DIR = os.path.dirname(os.path.realpath(__file__))
CONFIG_FILE_PATH = os.path.join(BASE_DIR, "ipa-config.yaml")
INVENTORY_MODULE_NAME_DEFAULT = 'completeIPA_inventory_v7'

# ==================== DIRECTORY AND PATH CONSTANTS ====================
# Primary Directories
TESSDATA_DIR = "/opt/homebrew/share/tessdata"
OUTPUT_DIR = os.path.join(BASE_DIR, "training_workdir")
FONTS_DIR = os.path.join(BASE_DIR, "Fonts")
CACHE_DIR = os.path.join(OUTPUT_DIR, "glyph_cache")
LOG_IPA_TRAINING_DIR = os.path.join(BASE_DIR, "log_ipa_training")

# Search Paths
TESSDATA_SEARCH_PATHS_DEFAULT = [
    "/opt/homebrew/share/tessdata",
    "/usr/local/share/tessdata",
    "/usr/share/tessdata",
    "./tessdata"
]
TESSDATA_BEST_SEARCH_PATHS_DEFAULT = [
    "/opt/homebrew/share/tessdata_best",
    "/usr/local/share/tessdata_best",
    "/usr/share/tessdata_best",
    "./tessdata_best"
]
JAVA8_SEARCH_PATHS_DEFAULT = [
    "/Library/Java/JavaVirtualMachines/temurin-8.jdk/Contents/Home/bin/java",
    "/Library/Java/JavaVirtualMachines/adoptopenjdk-8.jdk/Contents/Home/bin/java",
    "/opt/homebrew/opt/openjdk@8/bin/java",
    "/usr/local/opt/openjdk@8/bin/java",
    "java"
]

# Repository URLs
TESSDATA_REPO_URL_DEFAULT = "https://github.com/tesseract-ocr/tessdata_best.git"
LANGDATA_REPO_URL_DEFAULT = "https://github.com/tesseract-ocr/langdata.git"

# ==================== TESSERACT BINARY PATHS ====================
TESSERACT_BIN = shutil_which("tesseract") or "/opt/homebrew/bin/tesseract"
LSTMTRAINING_BIN = shutil_which("lstmtraining") or "/opt/homebrew/bin/lstmtraining"
COMBINE_TESSDATA_BIN = shutil_which("combine_tessdata") or "combine_tessdata"
UNICHARSET_EXTRACTOR_BIN = shutil_which("unicharset_extractor") or "unicharset_extractor"
MERGE_UNICHARSETS_BIN = shutil_which("merge_unicharsets") or "merge_unicharsets"
SET_UNICHARSET_PROPERTIES_BIN = shutil_which("set_unicharset_properties") or "set_unicharset_properties"
COMBINE_LANG_MODEL_BIN = shutil_which("combine_lang_model") or "combine_lang_model"
BASE_TRAINEDDATA = os.path.join(OUTPUT_DIR, LANG_CODE, f"{LANG_CODE}.traineddata")

# ==================== TRAINING PARAMETER DEFAULTS ====================
# Core Training Parameters
MAX_ITERATIONS_DEFAULT = 50000                     # Maximum training iterations
LEARNING_RATE_DEFAULT = 0.001                    #`The higher the value, the faster the initial learning
TARGET_ERROR_RATE_DEFAULT = 0.005                # 99.5% accuracy target
DEBUG_INTERVAL_DEFAULT = 1                       # Debug output interval for training runs
DEBUG_INTERVAL_DIAGNOSTICS_DEFAULT = 1           # Debug output interval for diagnostic runs
RATIO_TRAIN_DEFAULT = 0.9                        # train eval split ratio with decimal value = training weight , and the remainder is eval weight (ex. 0.9 = 90% train, 10% eval)
MAX_IMAGE_MB_DEFAULT = 32000                     # ~32GB limit for 64GB system

# Optimizer Parameters
MOMENTUM_DEFAULT = 0.95                          # INCREASED: 0.7 → 0.95 for better gradient smoothing
ADAM_BETA1_DEFAULT = 0.9                         # CHANGED: 0.95 → 0.9 for more responsive momentum
ADAM_BETA2_DEFAULT = 0.999                       # Adam optimizer beta2 (second moment parameter)
ADAM_BETA_DEFAULT = 0.999                        # Legacy compatibility - maps to beta2
WEIGHT_RANGE_DEFAULT = 0.1                       # Weight initialization range
NET_MODE_DEFAULT = 192                           # Default network mode (width 192)

# Advanced Training Control
CONSENSUS_THRESHOLD_DEFAULT = 0.95               # 95% consensus threshold for stability test
TRAINING_COMPLETION_THRESHOLD = 0.998            # 99.8% completion threshold for training success
MODEL_SELECTION_DELAY = 0.5                      # Sleep delay for model selection simulation (seconds)
ACCURACY_DECIMAL_PLACES = 1                      # Decimal places for accuracy display formatting
STABILITY_TEST_RENDERS_DEFAULT = 20             # Number of renders for stability test

# Early Stopping and Diagnostic Parameters
DIAGNOSTIC_ITERATIONS = 150
EARLY_STOPPING_PATIENCE = 20000                   # Stop after N iterations without BCER improvement (increased for tier5 complexity)
PERFECT_BCER_THRESHOLD = 500                       # Stop after N consecutive perfect BCER iterations (increased for tier5)
MEMORIZATION_THRESHOLD = 100                      # Stop after N memorization patterns detected (increased for tier5)
OVERFITTING_BCER_LIMIT = 0.01                   # BCER threshold for overfitting detection (0.005%)
RMS_STAGNATION_VARIANCE = 0.0001                  # RMS variance threshold for stagnation detection

# ==================== IMAGE GENERATION DEFAULTS ====================
IMG_DPI_DEFAULT = 72
FONT_SIZE_DEFAULT = 80
CELL_PADDING_DEFAULT = 20                          # THIS IS FOR TOP, BOTTOM, LEFT, & RIGHT CELL PADDING
CHARS_PER_LINE_DEFAULT = 10
PADDING_X_DEFAULT = 10                             # This is for image border padding, not cell padding
PADDING_Y_DEFAULT = 10                              # This is for image border padding, not cell padding
IMAGE_HEIGHT_DEFAULT = None                         # Calculated dynamically from largest character group

# ==================== SYSTEM RESOURCE DEFAULTS ====================
MIN_CPU_CORES_DEFAULT = 4               # Modern hardware assumption (2020+)

# Performance Environment Variables
PERFORMANCE_ENV_DEFAULTS = {
    "OPENBLAS_NUM_THREADS": "8",
    "MKL_NUM_THREADS": "8",
    "VECLIB_MAXIMUM_THREADS": "8",
    "NUMEXPR_NUM_THREADS": "8",
    "CPU_GOVERNOR": "performance"
}

# ==================== DEPENDENCY TIMEOUT CONSTANTS ====================
PACKAGE_INSTALL_TIMEOUT_DEFAULT = 100              # Package installation timeout (seconds)
SYSTEM_INSTALL_TIMEOUT_DEFAULT = 600               # System installation timeout (seconds)
GIT_OPERATION_TIMEOUT_DEFAULT = 300                # Git clone/fetch timeout (seconds)
JAVA_VALIDATION_TIMEOUT_DEFAULT = 10               # Java version check timeout (seconds)
JAVA_CHECK_TIMEOUT_DEFAULT = 5                     # Quick Java availability check (seconds)

# ==================== LOGGING CONFIGURATION ====================
# Log File Management
MAX_RUN_LOG_FILES = 10
MASTER_LOG_SIZE_THRESHOLD = 50 * 1024 * 1024  # 50MB

# Master Log File Names
MASTER_LOG_MAIN = "log_ipa_MASTER_LOG.log"
MASTER_LOG_ITERATION = "log_iterations_MASTER_LOG.log"
MASTER_LOG_TERMINAL = "log_terminal_ipa_MASTER_LOG.log"
MASTER_LOG_PROGRESS = "log_progress_MASTER_LOG.log"

# Dynamic Log Paths (Set at Runtime)
LOG_FILE = None
PRINT_TERMINAL_TO_LOG_FILE = None
iteration_log_file = None
VERSION_STRING = None

# ==================== NETWORK ARCHITECTURE CONFIGURATION ====================
NETWORK_ARCHITECTURE_DEFAULT = "tier5"  # Production-grade default (was "high_testing")
NETWORK_ARCHITECTURE_FALLBACK = "tier3" # Safe fallback for all error conditions
NETWORK_ARCHITECTURE_OPTIONS = ["tier1", "tier2", "tier3", "tier4", "tier5", "custom"]  # 'custom' for user-defined specs

# ==================== FILE PATTERN CONSTANTS ====================
TRAINING_PATTERNS = ["*.checkpoint", "*.traineddata"]
CACHE_PATTERNS = ["glyph_cache.pkl", "*.box", "*.tif", "*.lstmf"]
SUPPORTED_FONT_EXTENSIONS_DEFAULT = ['.ttf', '.otf']

# ==================== REQUIRED FILES AND DIRECTORIES ====================
REQUIRED_PROJECT_DIRS_DEFAULT = ["Fonts", "langdata", "training_workdir", "log_ipa_training"]

CRITICAL_IPA_FILES_DEFAULT = [
    "ipa_confusables_relevant.json",
    "unicode_confusables_complete_notation_coverage.json"
]

TESSDATA_CONFIG_FILES_DEFAULT = [
    "configs/lstm.train",
    "configs/api_config",
    "configs/bigram",
    "configs/box.train",
    "configs/unlv"
]

TESSDATA_MODEL_FILES_DEFAULT = ["osd.traineddata"]
REQUIRED_LANGDATA_FILES_DEFAULT = ["Latin.unicharset", "radical-stroke.txt"]

# ==================== JAVA AND SCROLLVIEW CONFIGURATION ====================
REQUIRED_JAVA_VERSION_DEFAULT = "1.8"

# Temporary placeholder for dependency module - will be properly defined during modernization
JAVA_PACKAGE_NAMES_DEFAULT = ["openjdk-8-jdk", "default-jre"]
REQUIRED_PYTHON_PACKAGES_DEFAULT = ["Pillow", "tqdm", "numpy", "PyYAML"]
TESSERACT_COMMAND_ALTERNATIVES_DEFAULT = ["tesseract", "/usr/local/bin/tesseract", "/opt/homebrew/bin/tesseract"]
TEXT_2_IMAGE_COMMAND_ALTERNATIVES_DEFAULT = ["text2image", "/usr/local/bin/text2image", "/opt/homebrew/bin/text2image"]
COMBINE_TESSDATA_COMMAND_ALTERNATIVES_DEFAULT = ["combine_tessdata", "/usr/local/bin/combine_tessdata", "/opt/homebrew/bin/combine_tessdata"]
WORDLIST_2_DAWG_COMMAND_ALTERNATIVES_DEFAULT = ["wordlist2dawg", "/usr/local/bin/wordlist2dawg", "/opt/homebrew/bin/wordlist2dawg"]
DAWG_2_WORDLIST_COMMAND_ALTERNATIVES_DEFAULT = ["dawg2wordlist", "/usr/local/bin/dawg2wordlist", "/opt/homebrew/bin/dawg2wordlist"]
LSTMTRAINING_COMMAND_ALTERNATIVES_DEFAULT = ["lstmtraining", "/usr/local/bin/lstmtraining", "/opt/homebrew/bin/lstmtraining"]
UNICHARSET_EXTRACTOR_COMMAND_ALTERNATIVES_DEFAULT = ["unicharset_extractor", "/usr/local/bin/unicharset_extractor", "/opt/homebrew/bin/unicharset_extractor"]
MFTRAINING_COMMAND_ALTERNATIVES_DEFAULT = ["mftraining", "/usr/local/bin/mftraining", "/opt/homebrew/bin/mftraining"]
CNTRAINING_COMMAND_ALTERNATIVES_DEFAULT = ["cntraining", "/usr/local/bin/cntraining", "/opt/homebrew/bin/cntraining"]
SHAPECLUSTERING_COMMAND_ALTERNATIVES_DEFAULT = ["shapeclustering", "/usr/local/bin/shapeclustering", "/opt/homebrew/bin/shapeclustering"]

SCROLLVIEW_JAR_SIGNATURES_DEFAULT = [
    "edu/umd/cs/piccolo/",
    "org/piccolo2d/",
    "META-INF/MANIFEST.MF"
]

SCROLLVIEW_STATE = {
    "checked": True,           # True to indicate we've checked
    "available": False,        # Set to True to pass dependency validation
    "path": "",
    "last_checked": None,
    "proc": None,             # Popen handle if launched by us
    "launch_background": False, # False to prevent background launching
    "auto_terminate": True     # True to automatically close after category tests complete
}

# ==================== FONT CONFIGURATION ====================
FONT_PREFERENCE_DEFAULT = [
    "DoulosSIL-Regular",
    "Charis-Regular",
    "Gentium-Regular",
    "Andika-Regular",
]

# ==================== FORMATTING CONSTANTS ====================
INDENT_L1 = ""
INDENT_L2 = "    "
INDENT_L3 = "        "
INDENT_L4 = "            "

# ==================== MODE DEFAULTS ====================
# Single source of truth for mode defaults


# ==================== COMMAND LINE MODE DETECTION ====================
# NOTE: HELP_MODE moved to resolve_execution_flags() in config_handling.py
# NOTE: VERBOSE_MODE, DEBUG_MODE, PRINT_MODE, RESET_MODE, PROMPT_MODE, TRAIN_NOW_MODE 
#       are now resolved via resolve_execution_flags() - placeholders here for import compatibility

# NOTE: Execution mode flags are resolved dynamically via resolve_execution_flags()
# These are initial defaults only, CLI flags will override them
VERBOSE_MODE = False  # Will be updated by resolve_execution_flags()
DEBUG_MODE = False    # Will be updated by resolve_execution_flags()
PRINT_MODE = True     # Will be updated by resolve_execution_flags()
RESET_MODE = False    # Will be updated by resolve_execution_flags()
PROMPT_MODE = False   # Will be updated by resolve_execution_flags()
TRAIN_NOW_MODE = False # Will be updated by resolve_execution_flags()
HELP_MODE = False     # Will be updated by resolve_execution_flags()


# ==================== DRY RUN MODE CONFIGURATION (DEFAULT MODES) ====================
# NOTE: Actual resolution happens in tesseract_ipa_config_handling.resolve_execution_flags()
# These are fallback defaults only - do not use directly in main script

# Default mode values (used as fallbacks when config/env/CLI not specified)
DRY_RUN_MODE = False
DRY_RUN_FAIL_MODE = False
DRY_RUN_MIXED_MODE = False
DRY_RUN_CREATE_PLACEHOLDERS = True  # Default to creating placeholder files in dry-run

# Internal counter for mixed mode (not a mode flag)
_DRY_RUN_MIX_COUNTER = 0

# ==================== SESSION SUMMARY CONFIGURATION ====================
SESSION_SUMMARY_JSON_PATH = None
for i, a in enumerate(sys.argv):
    if a.startswith("--session-summary-json="):
        SESSION_SUMMARY_JSON_PATH = a.split("=", 1)[1] or None
        break
    if a == "--session-summary-json":
        # Try to take next argv as value if present and not another flag
        if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--"):
            SESSION_SUMMARY_JSON_PATH = sys.argv[i + 1]
        else:
            SESSION_SUMMARY_JSON_PATH = None
        break

SESSION_SUMMARY_ENABLED = (
    SESSION_SUMMARY_JSON_PATH is not None or
    os.environ.get("TESSERACT_SESSION_JSON", "").lower() in ["1", "true", "yes"]
)

SESSION_JSON_DIR = SESSION_SUMMARY_JSON_PATH or LOG_IPA_TRAINING_DIR
# ==================== OUTPUT CAPTURE CONFIGURATION ====================

CAPTURE_STDOUT_TAIL = ("--capture-stdout-tail" in sys.argv) or (os.environ.get("TESSERACT_CAPTURE_STDOUT", "").lower() in ["1", "true", "yes"])
CAPTURE_STDERR_TAIL = ("--capture-stderr-tail" in sys.argv) or (os.environ.get("TESSERACT_CAPTURE_STDERR", "").lower() in ["1", "true", "yes"])

# ==================== RUNTIME VARIABLES (Set by Main Script) ====================
NET_SPEC = None              # Set dynamically by main script after network selection
CONFIG = None
file_logger = None
iteration_logger = None
file_handler = None
iteration_handler = None

FONTS = []                   # Set by glyph cache module
CHAR_COUNT = None            # Set by unicharset_generation_main()
TRAIN_LIST_PATH = None       # Set by lstmf_generation_main()
EVAL_LIST_PATH = None        # Set by lstmf_generation_main()
FINAL_CHARS = None
COMPONENT_GROUPS = None
STABLE_CACHE = None
EXCLUSIONS = None
MAX_ITERATIONS = None
LEARNING_RATE = None
DEBUG_INTERVAL = None
RATIO_TRAIN = None

NETWORK_CONFIGS = {
    "tier1": {
        "template": "[1,0,0,1 Ct2,2,8 Ct3,3,8 Mp3,3 Lfys24 Lfx24 O1c{char_count}]",
        "description": "Tier 1 network (LSTM width 24) - aggressive pooling, budget systems",
        "min_memory_gb": 4,
        "max_memory_gb": 8,
        "min_cpu_cores": MIN_CPU_CORES_DEFAULT,  # Use constant instead of hardcoded 2
        "complexity_score": 1,
        "lstm_width": 24,
        "conv_features": 8,
        "lstm_layers": 2,
        "pooling": "Mp3,3",
        "expected_speed": "fastest",
        "use_case": "Budget hardware, quick prototyping, CI/CD",
    },
    "tier2": {
        "template": "[1,0,0,1 Ct2,2,16 Ct3,3,16 Mp2,2 Lfys64 Lfx64 O1c{char_count}]",
        "description": "Tier 2 network (LSTM width 64) - balanced pooling, standard desktop systems",
        "min_memory_gb": 8,
        "max_memory_gb": 16,
        "min_cpu_cores": 4,
        "complexity_score": 2,
        "lstm_width": 64,
        "conv_features": 16,
        "lstm_layers": 2,
        "pooling": "Mp2,2",
        "expected_speed": "fast",
        "use_case": "Standard desktops, moderate accuracy needs",
    },
    "tier3": {
        "template": "[1,0,0,1 Ct2,2,32 Ct3,3,32 Lfys96 Lfx96 Lrx96 O1c{char_count}]",
        "description": "Tier 3 network (LSTM width 96) - no pooling, precision diacritic handling",
        "min_memory_gb": 16,
        "max_memory_gb": 32,
        "min_cpu_cores": 6,
        "complexity_score": 3,
        "lstm_width": 96,
        "conv_features": 32,
        "lstm_layers": 4,
        "pooling": "none",
        "expected_speed": "moderate",
        "use_case": "Production systems, high accuracy requirements",
    },
    "tier4": {
        "template": "[1,0,0,1 Ct3,3,128 Ct5,5,256 Ct5,5,512 Lfys1024 Lfx1024 Lrx1024 Lrx1024 Lrx1024 Lrx1024 O1c{char_count}]",
        "description": "Tier 4 network (LSTM width 128) - 4-layer LSTM, high accuracy",
        "min_memory_gb": 32,
        "max_memory_gb": 64,
        "min_cpu_cores": 8,
        "complexity_score": 4,
        "lstm_width": 128,
        "conv_features": 32,
        "lstm_layers": 4,
        "pooling": "none",
        "expected_speed": "slow",
        "use_case": "Research, publication quality, complex IPA analysis",
    },
    "tier5": {
        "template": "[1,0,0,1 Ct3,3,256 Ct5,5,512 Ct5,5,1024 Lfys2048 Lfx2048 Lrx2048 Lrx2048 Lrx2048 Lrx2048 Lrx2048 Lrx2048 O1c{char_count}]",
        "description": "Tier 5 network (LSTM width 256) - 4-layer LSTM, maximum accuracy",
        "min_memory_gb": 64,
        "max_memory_gb": 128,
        "min_cpu_cores": 12,
        "complexity_score": 5,
        "lstm_width": 256,
        "conv_features": 32,
        "lstm_layers": 4,
        "pooling": "none",
        "expected_speed": "very_slow",
        "use_case": "High-end workstations, research institutions, maximum quality",
    },
}
NET_SPEC_TEMPLATE = NETWORK_CONFIGS["tier3"]["template"]
_TQDM_ACTIVE = False


