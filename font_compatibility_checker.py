#!/usr/bin/env python3
"""
Font Compatibility Checker v2
Modular rewrite following Tesseract_Master_IPA_Train architecture pattern

Tests fonts against IPA inventories and generates exclusion files for:
- COMBINED_INVENTORY (main IPA categories + confusables + notations + precomposed)
- INVENTORY_WORD_GEN (11 categories for synthetic word generation)

Architecture:
- Modular design with independent xx_main() functions
- Helper functions defined ABOVE their module's main
- Clean main() orchestration block
- Self-contained modules with error handling
"""

import os
import sys
import glob
import argparse
from datetime import datetime
from collections import defaultdict
from pathlib import Path

# PIL for fallback detection
try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("Warning: PIL not available - install with: pip install Pillow")

# Font analysis
try:
    from fontTools.ttLib import TTFont
    FONTTOOLS_AVAILABLE = True
except ImportError:
    FONTTOOLS_AVAILABLE = False
    print("Warning: fontTools not available - install with: pip install fonttools")

# Import IPA inventories
try:
    from completeIPA_inventory_v9 import (
        INVENTORY_GROUPS,
        CONFUSABLES_INVENTORY,
        INVENTORY_NOTATIONS,
        INVENTORY_PRECOMP,
        INVENTORY_WORD_GEN
    )
    INVENTORIES_AVAILABLE = True
except ImportError:
    INVENTORIES_AVAILABLE = False
    print("Error: Cannot import inventories from completeIPA_inventory_v9.py")
    sys.exit(1)


# ============================================================================
# CONSTANTS
# ============================================================================

VERSION = "2.2.0"
SCRIPT_NAME = "font_compatibility_checker.py"

# Default font directory
DEFAULT_FONTS_DIR = "./fonts"

# Output directory structure (organized like v1)
def get_output_paths(fonts_dir):
    """Get organized output paths based on font directory.
    
    Args:
        fonts_dir (str): Font directory path
        
    Returns:
        dict: Dictionary of output paths
    """
    base_dir = Path(fonts_dir) / "font_analysis_outputs"
    
    return {
        "base_dir": base_dir,
        "reports_dir": base_dir / "compatibility_reports",
        "exclusions_dir": base_dir / "exclusions",
        "combined_exclusions": base_dir / "font_compatibility_exclusions.py",
        "wordgen_exclusions": base_dir / "font_compatibility_exclusions_wordgen.py",
        "report_file": base_dir / "compatibility_reports" / "font_compatibility_analysis.md",
    }


# ============================================================================
# MODULE 1: FONT DISCOVERY
# ============================================================================

def _validate_font_file(font_path):
    """Validate that a font file is readable and contains required tables.
    
    Args:
        font_path (str): Path to font file
        
    Returns:
        tuple: (is_valid: bool, error_message: str or None)
    """
    if not os.path.exists(font_path):
        return False, f"File not found: {font_path}"
    
    if not os.path.isfile(font_path):
        return False, f"Not a file: {font_path}"
    
    try:
        font = TTFont(font_path)
        
        # Check for required cmap table
        if 'cmap' not in font:
            return False, "Missing required 'cmap' table"
        
        font.close()
        return True, None
        
    except Exception as e:
        return False, f"Font validation error: {str(e)}"


def _discover_fonts_in_directory(fonts_dir):
    """Discover all TrueType and OpenType fonts in directory.
    
    Args:
        fonts_dir (str): Directory to search
        
    Returns:
        list: List of tuples (font_name, font_path)
    """
    if not os.path.exists(fonts_dir):
        return []
    
    fonts = []
    
    # Search for .ttf files
    for font_path in glob.glob(os.path.join(fonts_dir, "*.ttf")):
        font_name = os.path.splitext(os.path.basename(font_path))[0]
        fonts.append((font_name, font_path))
    
    # Search for .otf files
    for font_path in glob.glob(os.path.join(fonts_dir, "*.otf")):
        font_name = os.path.splitext(os.path.basename(font_path))[0]
        fonts.append((font_name, font_path))
    
    return sorted(fonts)


def font_discovery_main(fonts_dir=DEFAULT_FONTS_DIR):
    """Discover and validate fonts in specified directory.
    
    Args:
        fonts_dir (str): Directory containing font files
        
    Returns:
        dict: {
            'success': bool,
            'fonts': list of (font_name, font_path) tuples,
            'issues': list of error messages
        }
    """
    print(f"\n{'='*80}")
    print(f"{'='*30} FONT DISCOVERY {'='*32}")
    print(f"{'='*80}\n")
    
    issues = []
    
    # Validate fontTools availability
    if not FONTTOOLS_AVAILABLE:
        issues.append("fontTools library not available - cannot analyze fonts")
        print(f"❌ CRITICAL: {issues[0]}")
        return {
            'success': False,
            'fonts': [],
            'issues': issues
        }
    
    # Validate fonts directory
    if not os.path.exists(fonts_dir):
        issues.append(f"Fonts directory not found: {fonts_dir}")
        print(f"❌ {issues[0]}")
        return {
            'success': False,
            'fonts': [],
            'issues': issues
        }
    
    print(f"📂 Scanning directory: {fonts_dir}")
    
    # Discover fonts
    discovered_fonts = _discover_fonts_in_directory(fonts_dir)
    
    if not discovered_fonts:
        issues.append(f"No font files found in {fonts_dir}")
        print(f"⚠️  {issues[0]}")
        return {
            'success': False,
            'fonts': [],
            'issues': issues
        }
    
    print(f"📊 Found {len(discovered_fonts)} font files")
    
    # Validate each font
    valid_fonts = []
    invalid_count = 0
    
    for font_name, font_path in discovered_fonts:
        is_valid, error_msg = _validate_font_file(font_path)
        
        if is_valid:
            valid_fonts.append((font_name, font_path))
            print(f"   ✅ {font_name}")
        else:
            invalid_count += 1
            issue_msg = f"Invalid font {font_name}: {error_msg}"
            issues.append(issue_msg)
            print(f"   ❌ {font_name}: {error_msg}")
    
    # Summary
    print(f"\n📊 Font Discovery Summary:")
    print(f"   • Total discovered: {len(discovered_fonts)}")
    print(f"   • Valid fonts: {len(valid_fonts)}")
    print(f"   • Invalid fonts: {invalid_count}")
    
    if not valid_fonts:
        issues.append("No valid fonts available for analysis")
        print(f"\n❌ {issues[-1]}")
        return {
            'success': False,
            'fonts': [],
            'issues': issues
        }
    
    print(f"\n✅ Font discovery completed successfully")
    
    return {
        'success': True,
        'fonts': valid_fonts,
        'issues': issues
    }


# ============================================================================
# MODULE 2: CHARACTER SET ANALYSIS
# ============================================================================

def _test_character_has_glyph_pil(font, char):
    """Test if font has actual glyph (not fallback) for character using PIL.
    
    Enhanced detection for systematic fallback patterns where fonts render
    multiple unsupported characters with identical dimensions.
    
    Args:
        font: PIL ImageFont object
        char (str): Character to test
        
    Returns:
        bool: True if character has real glyph, False if fallback
    """
    try:
        # Get bbox for the test character
        char_bbox = font.getbbox(char)
        
        # If no bbox or zero dimensions, definitely not supported
        if (not char_bbox or 
            char_bbox[2] <= char_bbox[0] or 
            char_bbox[3] <= char_bbox[1]):
            return False
        
        char_width = char_bbox[2] - char_bbox[0]
        char_height = char_bbox[3] - char_bbox[1]
        char_dims = (char_width, char_height)
        
        # Test against multiple known fallback patterns
        fallback_chars = [
            "\ue000",  # Private Use Area
            "\ue001",  # Another Private Use Area
            "\ufffd",  # Unicode replacement character
            "□",       # White square (common fallback)
            "▯",       # White rectangle
        ]
        
        fallback_dimensions = []
        for fallback_char in fallback_chars:
            try:
                fallback_bbox = font.getbbox(fallback_char)
                if fallback_bbox:
                    fallback_width = fallback_bbox[2] - fallback_bbox[0]
                    fallback_height = fallback_bbox[3] - fallback_bbox[1]
                    fallback_dimensions.append((fallback_width, fallback_height))
            except:
                pass
        
        # If character matches ANY known fallback dimensions, likely not supported
        if char_dims in fallback_dimensions:
            return False
        
        # Check for suspiciously small glyphs (likely dots or minimal fallbacks)
        if char_width <= 2 or char_height <= 2:
            return False
        
        # Critical IPA characters (higher weight in fallback detection)
        critical_ipa_chars = [
            "ɡ", "θ", "ð", "ʃ", "ʒ", "ŋ", "ɾ", "ʔ",  # Full consonants
            "ɪ", "ɛ", "æ", "ɑ", "ɔ", "ə", "ʊ", "ʌ",  # Full vowels
            "ʣ", "ʤ", "ʥ", "ʦ", "ʧ", "ʨ", "ʩ",       # Deprecated affricates
        ]
        
        # Standard test sample
        standard_test_chars = [
            "A", "B", "a",         # Basic Latin
            "α", "β", "Γ",         # Greek
            "Ŋ", "Æ", "Ø",         # Latin variants
            "ˈ", "ː", "ˑ",         # Spacing Modifier Letters
            "ɥ", "ʜ", "ɕ",         # Extended IPA
            "ʰ", "1", "2", "[",    # Misc
        ]
        
        # Test critical IPA characters with stricter threshold
        critical_matching_count = 0
        critical_testable = 0
        
        for test_char in critical_ipa_chars:
            try:
                test_bbox = font.getbbox(test_char)
                if test_bbox:
                    test_width = test_bbox[2] - test_bbox[0]
                    test_height = test_bbox[3] - test_bbox[1]
                    critical_testable += 1
                    if (test_width, test_height) == char_dims:
                        critical_matching_count += 1
            except:
                pass
        
        # If >20% of critical IPA characters have identical dimensions, likely fallback
        if critical_testable > 0 and (critical_matching_count / critical_testable) > 0.2:
            return False
        
        # Test standard characters with normal threshold
        standard_matching_count = 0
        standard_testable = 0
        
        for test_char in standard_test_chars:
            try:
                test_bbox = font.getbbox(test_char)
                if test_bbox:
                    test_width = test_bbox[2] - test_bbox[0]
                    test_height = test_bbox[3] - test_bbox[1]
                    standard_testable += 1
                    if (test_width, test_height) == char_dims:
                        standard_matching_count += 1
            except:
                pass
        
        # If >30% of standard characters have identical dimensions, likely fallback
        total_testable = critical_testable + standard_testable
        total_matching = critical_matching_count + standard_matching_count
        
        if total_testable > 0 and (total_matching / total_testable) > 0.3:
            return False
        
        # Test against question mark (if char is not a question mark)
        if ord(char) != ord("?"):
            try:
                question_bbox = font.getbbox("?")
                if question_bbox:
                    question_width = question_bbox[2] - question_bbox[0]
                    question_height = question_bbox[3] - question_bbox[1]
                    if (char_width, char_height) == (question_width, question_height):
                        return False
            except:
                pass
        
        # If we get here, character likely has real glyph
        return True
        
    except Exception:
        return False


def _extract_font_codepoints_pil(font_path, combined_inventory):
    """Extract supported codepoints using PIL fallback detection.
    
    Tests each character from the combined inventory against the font
    using PIL ImageFont.getbbox() with enhanced fallback detection.
    
    Args:
        font_path (str): Path to font file
        combined_inventory (list): Combined inventory to test against
        
    Returns:
        set: Set of supported codepoint integers
    """
    supported_codepoints = set()
    
    try:
        font = ImageFont.truetype(font_path, 24)
        
        # Test every character in the inventory
        for _group_name, char_string in combined_inventory:
            characters = char_string.split()
            for char in characters:
                if char:
                    # Test each individual codepoint in the character
                    all_codepoints_supported = True
                    for individual_char in char:
                        if not _test_character_has_glyph_pil(font, individual_char):
                            all_codepoints_supported = False
                            break
                    
                    # Only add codepoints if all parts of the character are supported
                    if all_codepoints_supported:
                        for individual_char in char:
                            supported_codepoints.add(ord(individual_char))
        
        return supported_codepoints
        
    except Exception as e:
        print(f"   ⚠️  PIL fallback error: {e}")
        return set()


def _extract_font_codepoints(font_path):
    """Extract all supported Unicode codepoints from font.
    
    Args:
        font_path (str): Path to font file
        
    Returns:
        set: Set of supported codepoint integers
    """
    try:
        font = TTFont(font_path)
        codepoints = set()
        
        # Extract codepoints from all cmap tables
        for table in font['cmap'].tables:
            if hasattr(table, 'cmap'):
                codepoints.update(table.cmap.keys())
        
        font.close()
        return codepoints
        
    except Exception as e:
        print(f"   ⚠️  Error extracting codepoints: {e}")
        return set()


def _analyze_font_charset(font_name, font_path, combined_inventory=None, use_pil_fallback=False):
    """Analyze font's character support.
    
    Args:
        font_name (str): Font name
        font_path (str): Path to font file
        combined_inventory (list, optional): Combined inventory for PIL fallback
        use_pil_fallback (bool): Whether to use PIL fallback instead of fontTools
        
    Returns:
        dict: {
            'font_name': str,
            'font_path': str,
            'codepoints': set of integers,
            'char_count': int,
            'success': bool,
            'method': str  # 'fontTools' or 'PIL_fallback'
        }
    """
    if use_pil_fallback and PIL_AVAILABLE and combined_inventory:
        print(f"   Using PIL fallback detection")
        codepoints = _extract_font_codepoints_pil(font_path, combined_inventory)
        method = 'PIL_fallback'
    else:
        codepoints = _extract_font_codepoints(font_path)
        method = 'fontTools'
    
    return {
        'font_name': font_name,
        'font_path': font_path,
        'codepoints': codepoints,
        'char_count': len(codepoints),
        'success': len(codepoints) > 0,
        'method': method
    }


def charset_analysis_main(fonts, combined_inventory=None, use_pil_fallback=False):
    """Analyze character sets for all fonts.
    
    Args:
        fonts (list): List of (font_name, font_path) tuples
        combined_inventory (list, optional): Combined inventory for PIL fallback
        use_pil_fallback (bool): Whether to use PIL fallback detection
        
    Returns:
        dict: {
            'success': bool,
            'font_charsets': dict mapping font_name to charset data,
            'issues': list of error messages
        }
    """
    print(f"\n{'='*80}")
    print(f"{'='*28} CHARACTER SET ANALYSIS {'='*28}")
    print(f"{'='*80}\n")
    
    issues = []
    font_charsets = {}
    
    # Check if we need PIL fallback
    if use_pil_fallback and not PIL_AVAILABLE:
        issues.append("PIL fallback requested but PIL not available")
        print(f"⚠️  {issues[-1]}, falling back to fontTools")
        use_pil_fallback = False
    
    if not FONTTOOLS_AVAILABLE and not (use_pil_fallback and PIL_AVAILABLE):
        issues.append("Neither fontTools nor PIL available for character set analysis")
        print(f"❌ {issues[-1]}")
        return {
            'success': False,
            'font_charsets': {},
            'issues': issues
        }
    
    print(f"🔍 Analyzing {len(fonts)} fonts...")
    if use_pil_fallback:
        print(f"📝 Using PIL fallback detection (enhanced glyph detection)")
    else:
        print(f"📝 Using fontTools direct charset analysis")
    
    for font_name, font_path in fonts:
        print(f"\n📊 Analyzing: {font_name}")
        
        charset_data = _analyze_font_charset(font_name, font_path, combined_inventory, use_pil_fallback)
        
        if charset_data['success']:
            font_charsets[font_name] = charset_data
            print(f"   ✅ {charset_data['char_count']:,} codepoints supported ({charset_data['method']})")
        else:
            issue_msg = f"Failed to extract charset from {font_name}"
            issues.append(issue_msg)
            print(f"   ❌ {issue_msg}")
    
    # Summary
    print(f"\n📊 Character Set Analysis Summary:")
    print(f"   • Fonts analyzed: {len(fonts)}")
    print(f"   • Successful: {len(font_charsets)}")
    print(f"   • Failed: {len(issues)}")
    
    if not font_charsets:
        issues.append("No fonts successfully analyzed")
        print(f"\n❌ {issues[-1]}")
        return {
            'success': False,
            'font_charsets': {},
            'issues': issues
        }
    
    print(f"\n✅ Character set analysis completed successfully")
    
    return {
        'success': True,
        'font_charsets': font_charsets,
        'issues': issues
    }


# ============================================================================
# MODULE 3: INVENTORY VALIDATION
# ============================================================================

def _build_combined_inventory():
    """Build COMBINED_INVENTORY from individual inventory components.
    
    Returns:
        list: Combined inventory groups
    """
    # COMBINED_INVENTORY = INVENTORY_GROUPS + CONFUSABLES + NOTATIONS + PRECOMP
    # Note: INVENTORY_EXCLUSIONS doesn't exist in v9
    combined = []
    
    # Add INVENTORY_GROUPS (28 main IPA categories)
    combined.extend(INVENTORY_GROUPS)
    
    # Add CONFUSABLES_INVENTORY (64 confusable groups)
    combined.extend(CONFUSABLES_INVENTORY)
    
    # Add INVENTORY_NOTATIONS (brackets, quotes, operators)
    combined.extend(INVENTORY_NOTATIONS)
    
    # Add INVENTORY_PRECOMP (precomposed characters/ligatures)
    combined.extend(INVENTORY_PRECOMP)
    
    return combined


def _validate_inventory_structure(inventory_name, inventory_data):
    """Validate that inventory has correct structure.
    
    Args:
        inventory_name (str): Name of inventory for error messages
        inventory_data (list): Inventory data to validate
        
    Returns:
        tuple: (is_valid: bool, issues: list)
    """
    issues = []
    
    if not isinstance(inventory_data, list):
        issues.append(f"{inventory_name}: Not a list")
        return False, issues
    
    if len(inventory_data) == 0:
        issues.append(f"{inventory_name}: Empty inventory")
        return False, issues
    
    # Validate structure of each category
    for idx, category in enumerate(inventory_data):
        if not isinstance(category, (list, tuple)):
            issues.append(f"{inventory_name}[{idx}]: Not a list/tuple")
            continue
        
        if len(category) < 2:
            issues.append(f"{inventory_name}[{idx}]: Missing category name or characters")
            continue
        
        category_name = category[0]
        category_chars = category[1]
        
        if not isinstance(category_name, str):
            issues.append(f"{inventory_name}[{idx}]: Category name not a string")
        
        if not isinstance(category_chars, str):
            issues.append(f"{inventory_name}[{idx}]: Category characters not a string")
    
    return len(issues) == 0, issues


def inventory_validation_main():
    """Validate that all required inventories are available and well-formed.
    
    Returns:
        dict: {
            'success': bool,
            'combined_inventory': list,
            'wordgen_inventory': list,
            'issues': list of error messages
        }
    """
    print(f"\n{'='*80}")
    print(f"{'='*28} INVENTORY VALIDATION {'='*30}")
    print(f"{'='*80}\n")
    
    issues = []
    
    # Validate inventories are available
    if not INVENTORIES_AVAILABLE:
        issues.append("Cannot import inventories from completeIPA_inventory_v9.py")
        print(f"❌ {issues[0]}")
        return {
            'success': False,
            'combined_inventory': [],
            'wordgen_inventory': [],
            'issues': issues
        }
    
    print(f"📋 Validating inventory structures...")
    
    # Validate INVENTORY_GROUPS
    is_valid, group_issues = _validate_inventory_structure("INVENTORY_GROUPS", INVENTORY_GROUPS)
    if is_valid:
        print(f"   ✅ INVENTORY_GROUPS: {len(INVENTORY_GROUPS)} categories")
    else:
        issues.extend(group_issues)
        print(f"   ❌ INVENTORY_GROUPS: {len(group_issues)} issues")
    
    # Validate CONFUSABLES_INVENTORY
    is_valid, conf_issues = _validate_inventory_structure("CONFUSABLES_INVENTORY", CONFUSABLES_INVENTORY)
    if is_valid:
        print(f"   ✅ CONFUSABLES_INVENTORY: {len(CONFUSABLES_INVENTORY)} groups")
    else:
        issues.extend(conf_issues)
        print(f"   ❌ CONFUSABLES_INVENTORY: {len(conf_issues)} issues")
    
    # Validate INVENTORY_NOTATIONS
    is_valid, not_issues = _validate_inventory_structure("INVENTORY_NOTATIONS", INVENTORY_NOTATIONS)
    if is_valid:
        print(f"   ✅ INVENTORY_NOTATIONS: {len(INVENTORY_NOTATIONS)} categories")
    else:
        issues.extend(not_issues)
        print(f"   ❌ INVENTORY_NOTATIONS: {len(not_issues)} issues")
    
    # Validate INVENTORY_PRECOMP
    is_valid, pre_issues = _validate_inventory_structure("INVENTORY_PRECOMP", INVENTORY_PRECOMP)
    if is_valid:
        print(f"   ✅ INVENTORY_PRECOMP: {len(INVENTORY_PRECOMP)} categories")
    else:
        issues.extend(pre_issues)
        print(f"   ❌ INVENTORY_PRECOMP: {len(pre_issues)} issues")
    
    # Validate INVENTORY_WORD_GEN
    is_valid, wg_issues = _validate_inventory_structure("INVENTORY_WORD_GEN", INVENTORY_WORD_GEN)
    if is_valid:
        print(f"   ✅ INVENTORY_WORD_GEN: {len(INVENTORY_WORD_GEN)} categories")
    else:
        issues.extend(wg_issues)
        print(f"   ❌ INVENTORY_WORD_GEN: {len(wg_issues)} issues")
    
    if issues:
        print(f"\n❌ Inventory validation failed with {len(issues)} issues")
        return {
            'success': False,
            'combined_inventory': [],
            'wordgen_inventory': [],
            'issues': issues
        }
    
    # Build COMBINED_INVENTORY
    print(f"\n📊 Building COMBINED_INVENTORY...")
    combined_inventory = _build_combined_inventory()
    print(f"   ✅ {len(combined_inventory)} total categories")
    
    # Summary
    print(f"\n📊 Inventory Validation Summary:")
    print(f"   • INVENTORY_GROUPS: {len(INVENTORY_GROUPS)} categories")
    print(f"   • CONFUSABLES_INVENTORY: {len(CONFUSABLES_INVENTORY)} groups")
    print(f"   • INVENTORY_NOTATIONS: {len(INVENTORY_NOTATIONS)} categories")
    print(f"   • INVENTORY_PRECOMP: {len(INVENTORY_PRECOMP)} categories")
    print(f"   • COMBINED_INVENTORY: {len(combined_inventory)} categories")
    print(f"   • INVENTORY_WORD_GEN: {len(INVENTORY_WORD_GEN)} categories")
    
    print(f"\n✅ Inventory validation completed successfully")
    
    return {
        'success': True,
        'combined_inventory': combined_inventory,
        'wordgen_inventory': INVENTORY_WORD_GEN,
        'issues': []
    }


# ============================================================================
# MODULE 4: COMPATIBILITY TESTING (COMBINED_INVENTORY)
# ============================================================================

def _test_category_compatibility(category_name, category_chars, font_codepoints):
    """Test which characters in category are supported by font.
    
    Args:
        category_name (str): Name of category
        category_chars (str): String of characters in category (space-separated)
        font_codepoints (set): Set of codepoint integers supported by font
        
    Returns:
        dict: {
            'category_name': str,
            'total_chars': int,
            'compatible_chars': list,
            'incompatible_chars': list,
            'compatibility_rate': float
        }
    """
    compatible = []
    incompatible = []
    
    # Split on spaces to preserve multi-codepoint sequences (e.g., "◌ᷓ" = dotted circle + combining mark)
    char_list = category_chars.split()
    
    # Dotted circle placeholder (U+25CC) - used for visibility, not tested for compatibility
    DOTTED_CIRCLE = '\u25cc'
    
    # DEBUG
    if 'extipa_ext_combining' in category_name:
        print(f"\n   DEBUG {category_name}:")
        print(f"     char_list[0] = {repr(char_list[0])}")
        print(f"     Has dotted circle: {DOTTED_CIRCLE in char_list[0]}")
    
    for char in char_list:
        # Strip dotted circle placeholder for compatibility testing
        # (we only care if the combining mark is supported, not the visual placeholder)
        char_to_test = char.replace(DOTTED_CIRCLE, '')
        
        if not char_to_test:  # Skip if only dotted circle (shouldn't happen)
            continue
        
        # Check if ALL codepoints in the character sequence are supported
        all_supported = all(ord(c) in font_codepoints for c in char_to_test)
        
        # DEBUG
        if 'extipa_ext_combining' in category_name and not all_supported:
            print(f"     Incompatible: orig={repr(char)}, test={repr(char_to_test)}, appending={repr(char)}")
        
        if all_supported:
            compatible.append(char)  # Preserve dotted circle in output
        else:
            incompatible.append(char)  # Preserve dotted circle in output
    
    # DEBUG: Check if dotted circles preserved
    if 'combining' in category_name and incompatible:
        DOTTED_CIRCLE = '\u25cc'
        has_dotted = any(DOTTED_CIRCLE in c for c in incompatible)
        if not has_dotted:
            print(f"   ⚠️  DEBUG: {category_name} incompatible chars missing dotted circles!")
            print(f"      First incompatible: {repr(incompatible[0])}")
    
    total_chars = len(char_list)
    compatibility_rate = len(compatible) / total_chars if total_chars > 0 else 0.0
    
    return {
        'category_name': category_name,
        'total_chars': total_chars,
        'compatible_chars': compatible,
        'incompatible_chars': incompatible,
        'compatibility_rate': compatibility_rate
    }


def _test_font_combined_compatibility(font_name, font_charset, combined_inventory):
    """Test font compatibility against COMBINED_INVENTORY.
    
    Args:
        font_name (str): Font name
        font_charset (dict): Font charset data from charset_analysis_main
        combined_inventory (list): Combined inventory categories
        
    Returns:
        dict: {
            'font_name': str,
            'total_categories': int,
            'category_results': list of dicts,
            'total_compatible': int,
            'total_incompatible': int,
            'overall_compatibility_rate': float,
            'supported_codepoints': set
        }
    """
    font_codepoints = font_charset['codepoints']
    category_results = []
    total_compatible = 0
    total_incompatible = 0
    
    for category in combined_inventory:
        category_name = category[0]
        category_chars = category[1]
        
        result = _test_category_compatibility(category_name, category_chars, font_codepoints)
        category_results.append(result)
        
        total_compatible += len(result['compatible_chars'])
        total_incompatible += len(result['incompatible_chars'])
    
    total_chars = total_compatible + total_incompatible
    overall_rate = total_compatible / total_chars if total_chars > 0 else 0.0
    
    return {
        'font_name': font_name,
        'total_categories': len(combined_inventory),
        'category_results': category_results,
        'total_compatible': total_compatible,
        'total_incompatible': total_incompatible,
        'overall_compatibility_rate': overall_rate,
        'supported_codepoints': font_codepoints
    }


def compatibility_combined_main(font_charsets, combined_inventory):
    """Test all fonts against COMBINED_INVENTORY.
    
    Args:
        font_charsets (dict): Font charset data from charset_analysis_main
        combined_inventory (list): Combined inventory categories
        
    Returns:
        dict: {
            'success': bool,
            'compatibility_results': dict mapping font_name to results,
            'issues': list of error messages
        }
    """
    print(f"\n{'='*80}")
    print(f"{'='*20} COMPATIBILITY TESTING (COMBINED_INVENTORY) {'='*21}")
    print(f"{'='*80}\n")
    
    issues = []
    compatibility_results = {}
    
    print(f"🔍 Testing {len(font_charsets)} fonts against {len(combined_inventory)} categories...")
    
    for font_name, font_charset in font_charsets.items():
        print(f"\n📊 Testing: {font_name}")
        
        result = _test_font_combined_compatibility(font_name, font_charset, combined_inventory)
        compatibility_results[font_name] = result
        
        compat_pct = result['overall_compatibility_rate'] * 100
        print(f"   📈 Compatibility: {compat_pct:.1f}%")
        print(f"   ✅ Compatible: {result['total_compatible']:,} characters")
        print(f"   ❌ Incompatible: {result['total_incompatible']:,} characters")
    
    # Summary
    print(f"\n📊 COMBINED_INVENTORY Compatibility Summary:")
    print(f"   • Fonts tested: {len(compatibility_results)}")
    print(f"   • Categories tested: {len(combined_inventory)}")
    
    # Show overall compatibility rates
    for font_name, result in sorted(compatibility_results.items()):
        compat_pct = result['overall_compatibility_rate'] * 100
        print(f"   • {font_name}: {compat_pct:.1f}% compatible")
    
    print(f"\n✅ COMBINED_INVENTORY compatibility testing completed successfully")
    
    return {
        'success': True,
        'compatibility_results': compatibility_results,
        'inventory': combined_inventory,
        'total_categories': len(combined_inventory),
        'issues': issues
    }


# ============================================================================
# MODULE 5: COMPATIBILITY TESTING (INVENTORY_WORD_GEN)
# ============================================================================

def _test_font_wordgen_compatibility(font_name, font_charset, wordgen_inventory):
    """Test font compatibility against INVENTORY_WORD_GEN.
    
    Args:
        font_name (str): Font name
        font_charset (dict): Font charset data from charset_analysis_main
        wordgen_inventory (list): INVENTORY_WORD_GEN categories
        
    Returns:
        dict: {
            'font_name': str,
            'total_categories': int,
            'category_results': list of dicts,
            'total_compatible': int,
            'total_incompatible': int,
            'overall_compatibility_rate': float
        }
    """
    font_codepoints = font_charset['codepoints']
    category_results = []
    total_compatible = 0
    total_incompatible = 0
    
    for category in wordgen_inventory:
        category_name = category[0]
        category_chars = category[1]
        
        result = _test_category_compatibility(category_name, category_chars, font_codepoints)
        category_results.append(result)
        
        total_compatible += len(result['compatible_chars'])
        total_incompatible += len(result['incompatible_chars'])
    
    total_chars = total_compatible + total_incompatible
    overall_rate = total_compatible / total_chars if total_chars > 0 else 0.0
    
    return {
        'font_name': font_name,
        'total_categories': len(wordgen_inventory),
        'category_results': category_results,
        'total_compatible': total_compatible,
        'total_incompatible': total_incompatible,
        'overall_compatibility_rate': overall_rate
    }


def compatibility_wordgen_main(font_charsets, wordgen_inventory):
    """Test all fonts against INVENTORY_WORD_GEN.
    
    This is the critical module that was missing in v1, causing the bug
    where subscripts_spaced, superscripts_spaced, modifiers_spaced, and
    smallcaps_spaced incompatibilities were not being reported.
    
    Args:
        font_charsets (dict): Font charset data from charset_analysis_main
        wordgen_inventory (list): INVENTORY_WORD_GEN categories
        
    Returns:
        dict: {
            'success': bool,
            'compatibility_results': dict mapping font_name to results,
            'issues': list of error messages
        }
    """
    print(f"\n{'='*80}")
    print(f"{'='*20} COMPATIBILITY TESTING (INVENTORY_WORD_GEN) {'='*22}")
    print(f"{'='*80}\n")
    
    issues = []
    compatibility_results = {}
    
    print(f"🔍 Testing {len(font_charsets)} fonts against {len(wordgen_inventory)} wordgen categories...")
    
    for font_name, font_charset in font_charsets.items():
        print(f"\n📊 Testing: {font_name}")
        
        result = _test_font_wordgen_compatibility(font_name, font_charset, wordgen_inventory)
        compatibility_results[font_name] = result
        
        compat_pct = result['overall_compatibility_rate'] * 100
        print(f"   📈 Compatibility: {compat_pct:.1f}%")
        print(f"   ✅ Compatible: {result['total_compatible']:,} characters")
        print(f"   ❌ Incompatible: {result['total_incompatible']:,} characters")
        
        # Show category-level details for incompatibilities
        for cat_result in result['category_results']:
            if cat_result['incompatible_chars']:
                print(f"   ⚠️  {cat_result['category_name']}: {len(cat_result['incompatible_chars'])} incompatible")
    
    # Summary
    print(f"\n📊 INVENTORY_WORD_GEN Compatibility Summary:")
    print(f"   • Fonts tested: {len(compatibility_results)}")
    print(f"   • Wordgen categories tested: {len(wordgen_inventory)}")
    
    # Show overall compatibility rates
    for font_name, result in sorted(compatibility_results.items()):
        compat_pct = result['overall_compatibility_rate'] * 100
        incomp_count = result['total_incompatible']
        print(f"   • {font_name}: {compat_pct:.1f}% compatible ({incomp_count} incompatible)")
    
    print(f"\n✅ INVENTORY_WORD_GEN compatibility testing completed successfully")
    
    return {
        'success': True,
        'compatibility_results': compatibility_results,
        'inventory': wordgen_inventory,
        'total_categories': len(wordgen_inventory),
        'issues': issues
    }


# ============================================================================
# MODULE 6: EXCLUSION GENERATION
# ============================================================================

def _generate_exclusions_dict_combined(compatibility_results):
    """Generate exclusions dictionary for COMBINED_INVENTORY.
    
    Args:
        compatibility_results (dict): Results from compatibility_combined_main
        
    Returns:
        dict: Nested dict {font_name: {category_incompatible: 'chars'}}
    """
    exclusions = {}
    
    for font_name, result in compatibility_results.items():
        font_exclusions = {}
        
        for cat_result in result['category_results']:
            if cat_result['incompatible_chars']:
                # Generate exclusion key: category_name_incompatible
                exclusion_key = f"{cat_result['category_name']}_incompatible"
                # Space-separate to preserve multi-codepoint sequences (e.g., "◌ᷓ ◌ᷔ")
                incomp_chars = ' '.join(cat_result['incompatible_chars'])

                if 'extipa_ext_combining' in cat_result['category_name']:
                    DOTTED_CIRCLE = '\u25cc'
                    print(f"\n   DEBUG COMBINED: {font_name}, {cat_result['category_name']}")
                    print(f"     List[0]: {repr(cat_result['incompatible_chars'][0])}, has_dotted: {DOTTED_CIRCLE in cat_result['incompatible_chars'][0]}")
                    print(f"     joined[:30]: {repr(incomp_chars[:30])}")

                font_exclusions[exclusion_key] = incomp_chars
        
        if font_exclusions:
            exclusions[font_name] = font_exclusions
    
    return exclusions


def _generate_exclusions_dict_wordgen(compatibility_results):
    """Generate exclusions dictionary for INVENTORY_WORD_GEN.
    
    Args:
        compatibility_results (dict): Results from compatibility_wordgen_main
        
    Returns:
        dict: Nested dict {font_name: {category_incompatible: 'chars'}}
    """
    exclusions = {}
    
    for font_name, result in compatibility_results.items():
        font_exclusions = {}
        
        for cat_result in result['category_results']:
            if cat_result['incompatible_chars']:
                # Generate exclusion key: category_name_incompatible
                exclusion_key = f"{cat_result['category_name']}_incompatible"
                # Space-separate to preserve multi-codepoint sequences (e.g., "◌ᷓ ◌ᷔ")
                incomp_chars = ' '.join(cat_result['incompatible_chars'])
                font_exclusions[exclusion_key] = incomp_chars
        
        if font_exclusions:
            exclusions[font_name] = font_exclusions
    
    return exclusions


def _write_exclusions_file(exclusions_dict, output_file, inventory_type, use_unicode_escapes=False):
    """Write exclusions dictionary to Python file.
    
    Args:
        exclusions_dict (dict): Exclusions data
        output_file (str): Output file path
        inventory_type (str): Type of inventory ("COMBINED" or "WORDGEN")
        use_unicode_escapes (bool): If True, write characters as \\UXXXXXXXX escapes instead of raw Unicode
    """
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # File header
        f.write('#!/usr/bin/env python3\n')
        f.write('# -*- coding: utf-8 -*-\n')
        f.write(f'"""\n')
        f.write(f'Font Compatibility Exclusions ({inventory_type})\n')
        f.write(f'Generated by: {SCRIPT_NAME} v{VERSION}\n')
        f.write(f'Generated on: {timestamp} UTC\n')
        f.write(f'\n')
        f.write(f'This file contains characters that are incompatible with specific fonts\n')
        f.write(f'for the {inventory_type} inventory.\n')
        if use_unicode_escapes:
            f.write(f'\n')
            # Double backslash needed so file contains single backslash for documentation
            f.write('Note: Characters are encoded as Unicode escape sequences (\\\\UXXXXXXXX) to avoid\n')
            f.write(f'normalization issues in the word generation pipeline.\n')
        f.write(f'"""\n\n')
        
        # Exclusions data structure
        # Use appropriate variable name based on inventory type
        # Format: {"font": [("category", "chars"), ...], ...}
        var_name = f'FONT_EXCLUSIONS_{inventory_type}' if inventory_type != "COMBINED" else 'FONT_EXCLUSIONS'
        f.write(f'{var_name} = {{\n')
        
        for font_name in sorted(exclusions_dict.keys()):
            font_exclusions = exclusions_dict[font_name]
            f.write(f'    "{font_name}": [\n')
            
            for exclusion_key in sorted(font_exclusions.keys()):
                chars = font_exclusions[exclusion_key]
                
                if use_unicode_escapes:
                    # Convert each character to 8-digit Unicode escape sequence (\UXXXXXXXX)
                    # Input chars is space-separated, so split first to avoid escaping spaces
                    char_list = chars.split()
                    escaped_chars = ' '.join(
                        f'\\U{ord(char):08x}' if ord(char) > 127 else char
                        for char in char_list
                    )
                else:
                    # Just escape quotes and backslashes for Python string
                    # DEBUG
                    if 'extipa_ext_combining' in exclusion_key:
                        DOTTED_CIRCLE = '\u25cc'
                        print(f"\n   DEBUG WRITE: {exclusion_key}")
                        print(f"     chars (before escape): {repr(chars[:30])}, has_dotted: {DOTTED_CIRCLE in chars}")

                    escaped_chars = chars.replace('\\', '\\\\').replace('"', '\\"')
                
                f.write(f'        ("{exclusion_key}", "{escaped_chars}"),\n')
            
            f.write(f'    ],\n')
        
        f.write(f'}}\n')


def exclusion_generation_main(compat_combined_result, compat_wordgen_result, fonts_dir=DEFAULT_FONTS_DIR):
    """Generate exclusion files for both COMBINED and WORDGEN inventories.
    
    Args:
        compat_combined_result (dict): Results from compatibility_combined_main
        compat_wordgen_result (dict): Results from compatibility_wordgen_main
        fonts_dir (str): Font directory for output paths
        
    Returns:
        dict: {
            'success': bool,
            'combined_file': str,
            'wordgen_file': str,
            'issues': list of error messages
        }
    """
    print(f"\n{'='*80}")
    print(f"{'='*28} EXCLUSION GENERATION {'='*30}")
    print(f"{'='*80}\n")
    
    issues = []
    output_paths = get_output_paths(fonts_dir)
    
    # Generate COMBINED exclusions
    print(f"📝 Generating COMBINED_INVENTORY exclusions...")
    combined_exclusions = _generate_exclusions_dict_combined(
        compat_combined_result['compatibility_results']
    )
    
    try:
        _write_exclusions_file(combined_exclusions, str(output_paths['combined_exclusions']), "COMBINED", use_unicode_escapes=False)
        print(f"   ✅ Written: {output_paths['combined_exclusions']}")
        print(f"   📊 Fonts with exclusions: {len(combined_exclusions)}")
    except Exception as e:
        issue_msg = f"Failed to write {output_paths['combined_exclusions']}: {e}"
        issues.append(issue_msg)
        print(f"   ❌ {issue_msg}")
    
    # Generate WORDGEN exclusions
    print(f"\n📝 Generating INVENTORY_WORD_GEN exclusions...")
    wordgen_exclusions = _generate_exclusions_dict_wordgen(
        compat_wordgen_result['compatibility_results']
    )
    
    try:
        _write_exclusions_file(wordgen_exclusions, str(output_paths['wordgen_exclusions']), "WORDGEN", use_unicode_escapes=True)
        print(f"   ✅ Written: {output_paths['wordgen_exclusions']}")
        print(f"   📊 Fonts with exclusions: {len(wordgen_exclusions)}")
        print(f"   📝 Using 8-digit Unicode escape sequences (\\UXXXXXXXX) for normalization compatibility")
    except Exception as e:
        issue_msg = f"Failed to write {output_paths['wordgen_exclusions']}: {e}"
        issues.append(issue_msg)
        print(f"   ❌ {issue_msg}")
    
    # Summary
    print(f"\n📊 Exclusion Generation Summary:")
    print(f"   • COMBINED exclusions file: {output_paths['combined_exclusions']}")
    print(f"   • WORDGEN exclusions file: {output_paths['wordgen_exclusions']}")
    
    if issues:
        print(f"\n⚠️  Exclusion generation completed with {len(issues)} issues")
        return {
            'success': False,
            'combined_file': str(output_paths['combined_exclusions']),
            'wordgen_file': str(output_paths['wordgen_exclusions']),
            'issues': issues
        }
    
    print(f"\n✅ Exclusion files generated successfully")
    
    return {
        'success': True,
        'combined_file': str(output_paths['combined_exclusions']),
        'wordgen_file': str(output_paths['wordgen_exclusions']),
        'issues': []
    }


# ============================================================================
# MODULE 7: REPORT GENERATION
# ============================================================================

def _get_unicode_name(codepoint):
    """Get Unicode character name for reporting.
    
    Args:
        codepoint (int): Unicode codepoint
        
    Returns:
        str: Unicode character name or "UNKNOWN CHARACTER"
    """
    try:
        import unicodedata
        return unicodedata.name(chr(codepoint))
    except (ValueError, TypeError):
        return "UNKNOWN CHARACTER"


def _generate_markdown_report(font_result, compat_combined_result, compat_wordgen_result):
    """Generate comprehensive markdown compatibility report matching v1 format.
    
    Args:
        font_result (dict): Results from font_discovery_main
        compat_combined_result (dict): Results from compatibility_combined_main
        compat_wordgen_result (dict): Results from compatibility_wordgen_main
        
    Returns:
        str: Markdown report content
    """
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    
    lines = []
    
    # Header (matching v1 style)
    lines.append(f"# Dynamic Font Character Compatibility Analysis")
    lines.append(f"*Generated by {SCRIPT_NAME} v{VERSION}*")
    lines.append(f"*Testing against completeIPA_inventory_v9.py*")
    lines.append(f"*Generated: {timestamp}*")
    lines.append(f"")
    
    # Discovered Fonts
    lines.append(f"## Discovered Fonts")
    lines.append(f"")
    for font_name, _font_path in sorted(font_result['fonts']):
        lines.append(f"- **{font_name}**")
    lines.append(f"")
    
    # Inventory Statistics
    total_combined_chars = sum(
        len(cat_name.split()) 
        for cat_name, _chars in compat_combined_result.get('inventory', [])
    )
    total_wordgen_chars = sum(
        len(cat_name.split()) 
        for cat_name, _chars in compat_wordgen_result.get('inventory', [])
    )
    
    lines.append(f"## Inventory Statistics")
    lines.append(f"")
    lines.append(f"- **COMBINED_INVENTORY Groups:** {len(compat_combined_result.get('inventory', []))}")
    lines.append(f"- **COMBINED_INVENTORY Characters:** {compat_combined_result.get('total_categories', 'N/A')}")
    lines.append(f"- **INVENTORY_WORD_GEN Groups:** {len(compat_wordgen_result.get('inventory', []))}")
    lines.append(f"- **INVENTORY_WORD_GEN Characters:** {compat_wordgen_result.get('total_categories', 'N/A')}")
    lines.append(f"")
    
    # Representative Character Test (matching v1)
    lines.append(f"## Representative Character Test")
    lines.append(f"")
    
    # Define representative test cases from common IPA categories
    test_cases = [
        ("roman_lower", "a"),
        ("base_vowels", "ɑ"),
        ("base_fricatives", "θ"),
        ("full_cons", "ʔ"),
        ("greek_lower", "α"),
        ("tone_diacritics", "́"),  # Combining acute
        ("extipa_vms", "𝼥"),
    ]
    
    for cat_name, test_char in test_cases:
        # Find if this category exists and has the character
        codepoint = ord(test_char)
        lines.append(f"**{cat_name}: '{test_char}' (U+{codepoint:04X}):**")
        
        for font_name in sorted(compat_combined_result['compatibility_results'].keys()):
            font_charset = compat_combined_result['compatibility_results'][font_name]
            # Check if character is in supported set
            supported = codepoint in font_charset.get('supported_codepoints', set())
            status = "✅" if supported else "❌"
            lines.append(f"- {font_name}: {status}")
        lines.append(f"")
    
    # Complete Inventory Analysis - COMBINED_INVENTORY
    lines.append(f"## Complete COMBINED_INVENTORY Analysis")
    lines.append(f"")
    lines.append(f"Testing all characters from COMBINED_INVENTORY:")
    lines.append(f"")
    
    # Results Summary
    lines.append(f"## Results Summary - COMBINED_INVENTORY")
    lines.append(f"")
    lines.append(f"### Compatibility Statistics")
    lines.append(f"")
    
    for font_name in sorted(compat_combined_result['compatibility_results'].keys()):
        result = compat_combined_result['compatibility_results'][font_name]
        compatible = result['total_compatible']
        incompatible = result['total_incompatible']
        total = compatible + incompatible
        percentage = result['overall_compatibility_rate'] * 100
        
        lines.append(f"**{font_name.upper()}:**")
        lines.append(f"- Compatible: {compatible}/{total} ({percentage:.1f}%)")
        lines.append(f"- Incompatible: {incompatible}/{total}")
        lines.append(f"")
    
    # Detailed incompatible characters (matching v1 format)
    for font_name in sorted(compat_combined_result['compatibility_results'].keys()):
        result = compat_combined_result['compatibility_results'][font_name]
        
        lines.append(f"### {font_name.upper()} - Unsupported Characters (COMBINED)")
        lines.append(f"")
        
        incomp_cats = [cr for cr in result['category_results'] if cr['incompatible_chars']]
        
        if incomp_cats:
            for cat_result in incomp_cats:
                cat_name = cat_result['category_name']
                incomp_chars = cat_result['incompatible_chars']
                
                lines.append(f"**{cat_name}** (INCOMPATIBLE):")
                lines.append(f"```")
                lines.append(f'("{cat_name}_INCOMPATIBLE", "{" ".join(incomp_chars)}"),')
                lines.append(f"```")
                lines.append(f"")
                lines.append(f"Missing characters:")
                
                for char in incomp_chars:
                    codepoint = ord(char[0] if char[0] != '\u25cc' else char[1])
                    unicode_name = _get_unicode_name(codepoint)
                    lines.append(f"- {char} (U+{codepoint:04X}) - {unicode_name}")
                lines.append(f"")
        else:
            lines.append(f"✅ **All inventory characters supported!**")
            lines.append(f"")
    
    # Results Summary - INVENTORY_WORD_GEN
    lines.append(f"## Results Summary - INVENTORY_WORD_GEN")
    lines.append(f"")
    lines.append(f"### Compatibility Statistics")
    lines.append(f"")
    
    for font_name in sorted(compat_wordgen_result['compatibility_results'].keys()):
        result = compat_wordgen_result['compatibility_results'][font_name]
        compatible = result['total_compatible']
        incompatible = result['total_incompatible']
        total = compatible + incompatible
        percentage = result['overall_compatibility_rate'] * 100
        
        lines.append(f"**{font_name.upper()}:**")
        lines.append(f"- Compatible: {compatible}/{total} ({percentage:.1f}%)")
        lines.append(f"- Incompatible: {incompatible}/{total}")
        lines.append(f"")
    
    # Detailed incompatible characters for WORDGEN
    for font_name in sorted(compat_wordgen_result['compatibility_results'].keys()):
        result = compat_wordgen_result['compatibility_results'][font_name]
        
        lines.append(f"### {font_name.upper()} - Unsupported Characters (WORDGEN)")
        lines.append(f"")
        
        incomp_cats = [cr for cr in result['category_results'] if cr['incompatible_chars']]
        
        if incomp_cats:
            for cat_result in incomp_cats:
                cat_name = cat_result['category_name']
                incomp_chars = cat_result['incompatible_chars']
                
                lines.append(f"**{cat_name}** (INCOMPATIBLE):")
                lines.append(f"```")
                lines.append(f'("{cat_name}_INCOMPATIBLE", "{" ".join(incomp_chars)}"),')
                lines.append(f"```")
                lines.append(f"")
                lines.append(f"Missing characters:")
                
                for char in incomp_chars:
                    codepoint = ord(char[0])
                    unicode_name = _get_unicode_name(codepoint)
                    lines.append(f"- {char} (U+{codepoint:04X}) - {unicode_name}")
                lines.append(f"")
        else:
            lines.append(f"✅ **All wordgen characters supported!**")
            lines.append(f"")
    
    # Simplified Incompatible Characters Summary (matching v1)
    lines.append(f"## Simplified Incompatible Characters Summary")
    lines.append(f"")
    lines.append(f"*For easier integration and readability*")
    lines.append(f"")
    
    # COMBINED inventory summaries
    for font_name in sorted(compat_combined_result['compatibility_results'].keys()):
        result = compat_combined_result['compatibility_results'][font_name]
        
        lines.append(f"### {font_name.upper()} - Simplified Incompatible Inventory (COMBINED)")
        lines.append(f"")
        
        incomp_cats = [cr for cr in result['category_results'] if cr['incompatible_chars']]
        
        if incomp_cats:
            total_incomp = result['total_incompatible']
            compatible = result['total_compatible']
            total = compatible + total_incomp
            percentage = (total_incomp / total * 100) if total > 0 else 0
            
            lines.append(f"*Total: {total_incomp} characters incompatible ({percentage:.1f}% of inventory)*")
            lines.append(f"")
            lines.append(f"```python")
            lines.append(f"# {font_name.upper()} Font Incompatible Inventory (COMBINED)")
            lines.append(f"{font_name.upper()}_COMBINED_INCOMPATIBLE = [")
            
            for cat_result in incomp_cats:
                cat_name = cat_result['category_name']
                incomp_chars = cat_result['incompatible_chars']
                char_count = len(incomp_chars)
                char_string = " ".join(incomp_chars)
                
                lines.append(f"    # {cat_name.replace('_', ' ').title()} - {char_count} missing")
                lines.append(f'    ("{cat_name}_incompatible", "{char_string}"),')
                lines.append(f"")
            
            lines.append(f"]")
            lines.append(f"```")
            lines.append(f"")
            
            lines.append(f"**Impact Summary:**")
            for cat_result in incomp_cats:
                cat_name = cat_result['category_name']
                char_count = len(cat_result['incompatible_chars'])
                lines.append(f"- **{cat_name}:** {char_count} missing characters")
            lines.append(f"")
        else:
            lines.append(f"```python")
            lines.append(f"# {font_name.upper()} - All COMBINED characters supported!")
            lines.append(f"{font_name.upper()}_COMBINED_INCOMPATIBLE = []")
            lines.append(f"```")
            lines.append(f"")
            lines.append(f"✅ **All inventory characters supported - excellent for training!**")
            lines.append(f"")
    
    # WORDGEN inventory summaries
    for font_name in sorted(compat_wordgen_result['compatibility_results'].keys()):
        result = compat_wordgen_result['compatibility_results'][font_name]
        
        lines.append(f"### {font_name.upper()} - Simplified Incompatible Inventory (WORDGEN)")
        lines.append(f"")
        
        incomp_cats = [cr for cr in result['category_results'] if cr['incompatible_chars']]
        
        if incomp_cats:
            total_incomp = result['total_incompatible']
            compatible = result['total_compatible']
            total = compatible + total_incomp
            percentage = (total_incomp / total * 100) if total > 0 else 0
            
            lines.append(f"*Total: {total_incomp} characters incompatible ({percentage:.1f}% of wordgen inventory)*")
            lines.append(f"")
            lines.append(f"```python")
            lines.append(f"# {font_name.upper()} Font Incompatible Inventory (WORDGEN)")
            lines.append(f"{font_name.upper()}_WORDGEN_INCOMPATIBLE = [")
            
            for cat_result in incomp_cats:
                cat_name = cat_result['category_name']
                incomp_chars = cat_result['incompatible_chars']
                char_count = len(incomp_chars)
                char_string = " ".join(incomp_chars)
                
                lines.append(f"    # {cat_name.replace('_', ' ').title()} - {char_count} missing")
                lines.append(f'    ("{cat_name}_incompatible", "{char_string}"),')
                lines.append(f"")
            
            lines.append(f"]")
            lines.append(f"```")
            lines.append(f"")
            
            lines.append(f"**Impact Summary:**")
            for cat_result in incomp_cats:
                cat_name = cat_result['category_name']
                char_count = len(cat_result['incompatible_chars'])
                lines.append(f"- **{cat_name}:** {char_count} missing characters")
            lines.append(f"")
        else:
            lines.append(f"```python")
            lines.append(f"# {font_name.upper()} - All WORDGEN characters supported!")
            lines.append(f"{font_name.upper()}_WORDGEN_INCOMPATIBLE = []")
            lines.append(f"```")
            lines.append(f"")
            lines.append(f"✅ **All wordgen characters supported - excellent for training!**")
            lines.append(f"")
    
    return '\n'.join(lines)


def report_generation_main(font_result, compat_combined_result, compat_wordgen_result, fonts_dir=DEFAULT_FONTS_DIR):
    """Generate comprehensive markdown compatibility report.
    
    Args:
        font_result (dict): Results from font_discovery_main
        compat_combined_result (dict): Results from compatibility_combined_main
        compat_wordgen_result (dict): Results from compatibility_wordgen_main
        fonts_dir (str): Font directory for output paths
        
    Returns:
        dict: {
            'success': bool,
            'report_file': str,
            'issues': list of error messages
        }
    """
    print(f"\n{'='*80}")
    print(f"{'='*29} REPORT GENERATION {'='*30}")
    print(f"{'='*80}\n")
    
    issues = []
    output_paths = get_output_paths(fonts_dir)
    report_file = str(output_paths['report_file'])
    
    print(f"📝 Generating markdown compatibility report...")
    
    try:
        report_content = _generate_markdown_report(
            font_result,
            compat_combined_result,
            compat_wordgen_result
        )
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"   ✅ Written: {report_file}")
        
        # Calculate report statistics
        line_count = report_content.count('\n')
        print(f"   📊 Report lines: {line_count}")
        
    except Exception as e:
        issue_msg = f"Failed to generate report: {e}"
        issues.append(issue_msg)
        print(f"   ❌ {issue_msg}")
        return {
            'success': False,
            'report_file': report_file,
            'issues': issues
        }
    
    print(f"\n✅ Report generation completed successfully")
    
    return {
        'success': True,
        'report_file': report_file,
        'issues': []
    }


# ============================================================================
# MODULE 8: COMPATIBLE INVENTORY GENERATION
# ============================================================================

def _write_compatible_inventory_file(font_name, compatible_groups, output_file):
    """Write font-specific compatible inventory file.
    
    Args:
        font_name (str): Font name
        compatible_groups (list): List of (category_name, char_string) tuples
        output_file (str): Output file path
    """
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("#!/usr/bin/env python3\n\n")
        f.write(f"# {font_name.capitalize()} Font Compatible IPA Inventory\n")
        f.write(f"# Auto-generated compatibility subset from completeIPA_inventory_v9.py\n")
        f.write(f"# Generated by {SCRIPT_NAME} v{VERSION}\n")
        f.write(f"# Generated: {timestamp}\n\n")
        f.write("INVENTORY_GROUPS = [\n")
        
        for group_name, char_string in compatible_groups:
            f.write(f'    ("{group_name}", "{char_string}"),\n')
        
        f.write("]\n")


def compatible_inventory_main(font_charsets, combined_inventory, fonts_dir=DEFAULT_FONTS_DIR):
    """Generate font-specific inventory files with only supported characters.
    
    Creates per-font Python inventory files containing only the characters
    that font can actually render (useful for font-specific training).
    
    Args:
        font_charsets (dict): Font charset data from charset_analysis_main
        combined_inventory (list): Combined inventory categories
        fonts_dir (str): Font directory for output paths
        
    Returns:
        dict: {
            'success': bool,
            'generated_files': list of file paths,
            'issues': list of error messages
        }
    """
    print(f"\n{'='*80}")
    print(f"{'='*21} COMPATIBLE INVENTORY GENERATION {'='*23}")
    print(f"{'='*80}\n")
    
    issues = []
    generated_files = []
    output_paths = get_output_paths(fonts_dir)
    inventories_dir = output_paths['base_dir'] / "compatible_inventories"
    
    # Create output directory
    os.makedirs(inventories_dir, exist_ok=True)
    
    print(f"🔧 Generating compatible inventory files...")
    print(f"📁 Output directory: {inventories_dir}")
    
    for font_name, font_charset in font_charsets.items():
        print(f"\n📝 Processing: {font_name}")
        
        font_codepoints = font_charset['codepoints']
        compatible_groups = []
        
        for category_name, category_chars in combined_inventory:
            characters = category_chars.split()
            compatible_chars = []
            
            for char in characters:
                if char:
                    # Test ALL codepoints in the sequence
                    all_supported = True
                    for individual_char in char:
                        if ord(individual_char) not in font_codepoints:
                            all_supported = False
                            break
                    
                    if all_supported:
                        compatible_chars.append(char)
            
            if compatible_chars:
                compatible_groups.append((category_name, " ".join(compatible_chars)))
        
        # Write file
        output_file = inventories_dir / f"completeIPA_inventory_{font_name}_compatible.py"
        
        try:
            _write_compatible_inventory_file(font_name, compatible_groups, str(output_file))
            generated_files.append(str(output_file))
            print(f"   ✅ Generated: {output_file.name} ({len(compatible_groups)} groups)")
        except Exception as e:
            issue_msg = f"Failed to write {output_file}: {e}"
            issues.append(issue_msg)
            print(f"   ❌ {issue_msg}")
    
    # Summary
    print(f"\n📊 Compatible Inventory Summary:")
    print(f"   • Fonts processed: {len(font_charsets)}")
    print(f"   • Files generated: {len(generated_files)}")
    print(f"   • Output directory: {inventories_dir}")
    
    if issues:
        print(f"\n⚠️  Compatible inventory generation completed with {len(issues)} issues")
        return {
            'success': False,
            'generated_files': generated_files,
            'issues': issues
        }
    
    print(f"\n✅ Compatible inventory generation completed successfully")
    
    return {
        'success': True,
        'generated_files': generated_files,
        'issues': []
    }


# ============================================================================
# MODULE 9: CONSOLE ANALYSIS
# ============================================================================

def console_analysis_main(font_charsets, combined_inventory):
    """Interactive console-based compatibility analysis.
    
    Displays detailed incompatibility information organized by font
    with inventory-style output format (useful for debugging).
    
    Args:
        font_charsets (dict): Font charset data from charset_analysis_main
        combined_inventory (list): Combined inventory categories
        
    Returns:
        dict: {
            'success': bool,
            'issues': list of error messages
        }
    """
    print(f"\n{'='*80}")
    print(f"{'='*24} CONSOLE ANALYSIS MODE {'='*28}")
    print(f"{'='*80}\n")
    
    issues = []
    
    # Build incompatibility data structure
    incompatible_by_font = {font_name: {} for font_name in font_charsets.keys()}
    
    print(f"🔍 Analyzing {len(combined_inventory)} inventory groups...")
    
    for category_name, category_chars in combined_inventory:
        print(f"   Analyzing: {category_name}")
        characters = category_chars.split()
        
        for char in characters:
            if char:
                # Test each font
                for font_name, font_charset in font_charsets.items():
                    font_codepoints = font_charset['codepoints']
                    
                    # Check if all codepoints in char are supported
                    unsupported = False
                    for individual_char in char:
                        if ord(individual_char) not in font_codepoints:
                            unsupported = True
                            break
                    
                    if unsupported:
                        if category_name not in incompatible_by_font[font_name]:
                            incompatible_by_font[font_name][category_name] = []
                        
                        # Avoid duplicates
                        if char not in [item['char'] for item in incompatible_by_font[font_name][category_name]]:
                            codepoint = ord(char[0])
                            incompatible_by_font[font_name][category_name].append({
                                'char': char,
                                'codepoint': f"U+{codepoint:04X}",
                                'unicode_name': _get_unicode_name(codepoint)
                            })
    
    # Display results in inventory format
    print(f"\n{'='*80}")
    print(f"INCOMPATIBLE CHARACTERS BY FONT")
    print(f"{'='*80}")
    
    for font_name in sorted(incompatible_by_font.keys()):
        print(f"\n## {font_name.upper()} - UNSUPPORTED CHARACTERS")
        print(f"{'-'*50}")
        
        if incompatible_by_font[font_name]:
            for category_name, chars in sorted(incompatible_by_font[font_name].items()):
                char_list = [f"{c['char']} ({c['codepoint']})" for c in chars]
                char_string = " ".join([c['char'] for c in chars])
                
                print(f'("{category_name}_INCOMPATIBLE", "{char_string}"),')
                print(f"# Missing: {', '.join(char_list)}")
                print()
        else:
            print("✅ All inventory characters supported!")
        
        print()
    
    print(f"\n✅ Console analysis completed successfully")
    
    return {
        'success': True,
        'issues': []
    }


# ============================================================================
# MAIN ORCHESTRATION
# ============================================================================

def main():
    """Main orchestration function - coordinates all modules."""
    parser = argparse.ArgumentParser(
        description="Font Compatibility Checker v2 - Test fonts against IPA inventories"
    )
    parser.add_argument(
        '--fonts-dir',
        default=DEFAULT_FONTS_DIR,
        help=f"Directory containing font files (default: {DEFAULT_FONTS_DIR})"
    )
    parser.add_argument(
        '--generate-exclusions',
        action='store_true',
        help="Generate exclusion files for incompatible characters"
    )
    parser.add_argument(
        '--use-pil-fallback',
        action='store_true',
        help="Use PIL-based glyph detection (fallback for fonts without fontTools support)"
    )
    parser.add_argument(
        '--generate-compatible',
        action='store_true',
        help="Generate font-specific compatible inventory files"
    )
    parser.add_argument(
        '--console-analysis',
        action='store_true',
        help="Run interactive console-based compatibility analysis"
    )
    parser.add_argument(
        '--generate-all-reports',
        action='store_true',
        help="Generate all reports: exclusions + compatible inventories + markdown report"
    )
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print(f"Font Compatibility Checker v{VERSION}")
    print(f"{'='*80}")
    
    # Create organized output directories if generating any files
    if args.generate_exclusions or args.generate_compatible or args.generate_all_reports:
        output_paths = get_output_paths(args.fonts_dir)
        for dir_path in [output_paths['reports_dir'], output_paths['exclusions_dir']]:
            os.makedirs(dir_path, exist_ok=True)
        print(f"\n📁 Output directories:")
        print(f"   • Reports: {output_paths['reports_dir']}")
        print(f"   • Exclusions: {output_paths['exclusions_dir']}")
    
    # Module 1: Font Discovery
    font_result = font_discovery_main(args.fonts_dir)
    if not font_result['success']:
        print(f"\n❌ Font discovery failed - cannot continue")
        sys.exit(1)
    
    # Module 3: Inventory Validation (run before charset analysis for PIL fallback)
    inventory_result = inventory_validation_main()
    if not inventory_result['success']:
        print(f"\n❌ Inventory validation failed - cannot continue")
        sys.exit(1)
    
    # Module 2: Character Set Analysis (with optional PIL fallback)
    charset_result = charset_analysis_main(
        font_result['fonts'],
        combined_inventory=inventory_result['combined_inventory'],
        use_pil_fallback=args.use_pil_fallback
    )
    if not charset_result['success']:
        print(f"\n❌ Character set analysis failed - cannot continue")
        sys.exit(1)
    
    # Module 4: Compatibility Testing (COMBINED_INVENTORY)
    compat_combined_result = compatibility_combined_main(
        charset_result['font_charsets'],
        inventory_result['combined_inventory']
    )
    if not compat_combined_result['success']:
        print(f"\n❌ COMBINED_INVENTORY compatibility testing failed - cannot continue")
        sys.exit(1)
    
    # Module 5: Compatibility Testing (INVENTORY_WORD_GEN)
    compat_wordgen_result = compatibility_wordgen_main(
        charset_result['font_charsets'],
        inventory_result['wordgen_inventory']
    )
    if not compat_wordgen_result['success']:
        print(f"\n❌ INVENTORY_WORD_GEN compatibility testing failed - cannot continue")
        sys.exit(1)
    
    # Module 6: Exclusion Generation
    if args.generate_exclusions or args.generate_all_reports:
        exclusion_result = exclusion_generation_main(
            compat_combined_result,
            compat_wordgen_result,
            fonts_dir=args.fonts_dir
        )
        if not exclusion_result['success']:
            print(f"\n⚠️  Exclusion generation completed with issues")
            # Don't exit - this is non-critical
        
        # Module 7: Report Generation
        report_result = report_generation_main(
            font_result,
            compat_combined_result,
            compat_wordgen_result,
            fonts_dir=args.fonts_dir
        )
        if not report_result['success']:
            print(f"\n⚠️  Report generation failed")
            # Don't exit - this is non-critical
    
    # Module 8: Compatible Inventory Generation
    if args.generate_compatible or args.generate_all_reports:
        compatible_result = compatible_inventory_main(
            charset_result['font_charsets'],
            inventory_result['combined_inventory'],
            fonts_dir=args.fonts_dir
        )
        if not compatible_result['success']:
            print(f"\n⚠️  Compatible inventory generation completed with issues")
            # Don't exit - this is non-critical
    
    # Module 9: Console Analysis
    if args.console_analysis:
        console_result = console_analysis_main(
            charset_result['font_charsets'],
            inventory_result['combined_inventory']
        )
        if not console_result['success']:
            print(f"\n⚠️  Console analysis completed with issues")
            # Don't exit - this is non-critical
    
    print(f"\n✅ All modules completed successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
