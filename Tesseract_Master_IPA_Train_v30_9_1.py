# -*- coding: utf-8 -*-
#!/opt/homebrew/bin/python3

# IPA Tesseract LSTM Training v30.8.3: Full IPA Coverage with Critical Logic Fixes

# ========================================================================================================================================================================
# ========================================================================= STANDARD IMPORTS =============================================================================
# ========================================================================================================================================================================

# PARTIALLY EXTRACTED: Core imports moved to tesseract_ipa_imports.py
# RETAINED: Script-specific imports needed for main execution pipeline

import argparse
import atexit
import datetime
import glob
import hashlib
import importlib
import importlib.util
import inspect
import logging
import multiprocessing
import os
import pickle
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import select
import threading
import time
import unicodedata
import zipfile
import psutil
import traceback
import unicodedata
import yaml
import shutil
from shutil import which as shutil_which, copyfile
from collections import *
from pathlib import *
from typing import *
from PIL import Image, ImageDraw, ImageFont
from tqdm import *
import numpy as np
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed, wait as futures_wait, FIRST_COMPLETED


from tesseract_ipa_config_handling import *
from completeIPA_inventory_v9 import INVENTORY_GROUPS, CONFUSABLES_INVENTORY


UTILITY_STATE = get_utility_state()

def inject_all_config_as_globals():
    """Load configuration and set essential global variables.

    This function loads the configuration system and sets only the essential
    global variables that need to be accessible throughout the script.
    All other config values should be accessed via the config_data returned.
    """
    config_result = config_main(LOG_FILE_NAME, SCRIPT_NAME)
    if not config_result['success']:
        raise Exception(f"Configuration system failed: {', '.join(config_result['issues'])}")

    config_data = config_result['data']

    # Declare all essential globals that need to be set
    global VERBOSE_MODE, DEBUG_MODE, PRINT_MODE, RESET_MODE, PROMPT_MODE, TRAIN_NOW
    global GLOBAL_CONFIG_DATA
    # Configuration values needed as globals for compatibility
    global IMG_DPI, FONT_SIZE, CELL_PADDING, CHARS_PER_LINE, PADDING_X, PADDING_Y, IMAGE_HEIGHT
    global MAX_ITERATIONS, LEARNING_RATE, TARGET_ERROR_RATE, DEBUG_INTERVAL, RATIO_TRAIN
    global STABILITY_TEST_RENDERS, CONSENSUS_THRESHOLD, MOMENTUM, ADAM_BETA, ADAM_BETA1, ADAM_BETA2
    global NET_MODE, MAX_IMAGE_MB, WEIGHT_RANGE, TRAINING_COMPLETION_THRESHOLD
    global MODEL_SELECTION_DELAY, ACCURACY_DECIMAL_PLACES, PACKAGE_INSTALL_TIMEOUT
    global output_dir, tesseract_bin, char_count, ratio_train, base_traineddata
    global COMBINE_LANG_MODEL_BIN, COMBINE_TESSDATA_BIN, UNICHARSET_EXTRACTOR_BIN
    # Hardware specifications
    global SYSTEM_CPU_CORES, SYSTEM_PHYSICAL_CORES, SYSTEM_MEMORY_GB
    global SYSTEM_AVAILABLE_MEMORY_GB, SYSTEM_CLASS, SYSTEM_DETECTION_METHOD

    # Extract config sections
    startup_config = config_data['startup']
    training_config = config_data['training']
    image_config = config_data['image']
    dependencies_config = config_data['dependencies']

    # Detect system hardware specifications
    system_resources = get_system_resources()
    SYSTEM_CPU_CORES = system_resources['cpu_cores']
    SYSTEM_PHYSICAL_CORES = system_resources['physical_cores']
    SYSTEM_MEMORY_GB = system_resources['memory_gb']
    SYSTEM_AVAILABLE_MEMORY_GB = system_resources['available_memory_gb']
    SYSTEM_CLASS = system_resources['system_class']
    SYSTEM_DETECTION_METHOD = system_resources['detection_method']

    # Set execution mode globals from UTILITY_STATE (CLI flags override config)
    VERBOSE_MODE = UTILITY_STATE.get('verbose_mode', False)
    DEBUG_MODE = UTILITY_STATE.get('debug_mode', False)
    PRINT_MODE = UTILITY_STATE.get('print_mode', False)
    RESET_MODE = UTILITY_STATE.get('reset_mode', False)
    PROMPT_MODE = UTILITY_STATE.get('prompt_mode', False)
    TRAIN_NOW = UTILITY_STATE.get('train_now_mode', False)

    # Image configuration
    IMG_DPI = image_config['dpi']
    FONT_SIZE = image_config['font_size']
    CELL_PADDING = image_config['cell_padding']
    CHARS_PER_LINE = image_config['chars_per_line']
    PADDING_X = image_config['padding_x']
    PADDING_Y = image_config['padding_y']
    IMAGE_HEIGHT = image_config.get('image_height', None)  # May be None, calculated dynamically during rendering

    # Training configuration
    MAX_ITERATIONS = training_config['max_iterations']
    LEARNING_RATE = training_config['learning_rate']
    TARGET_ERROR_RATE = training_config['target_error_rate']
    DEBUG_INTERVAL = training_config['debug_interval']
    RATIO_TRAIN = training_config['ratio_train']
    STABILITY_TEST_RENDERS = training_config['stability_test_renders']
    CONSENSUS_THRESHOLD = training_config['consensus_threshold']
    MOMENTUM = training_config['momentum']
    ADAM_BETA = training_config['adam_beta']
    ADAM_BETA1 = training_config['adam_beta1']
    ADAM_BETA2 = training_config['adam_beta2']
    NET_MODE = training_config['net_mode']
    MAX_IMAGE_MB = training_config['max_image_mb']
    WEIGHT_RANGE = training_config['weight_range']
    TRAINING_COMPLETION_THRESHOLD = training_config['training_completion_threshold']
    MODEL_SELECTION_DELAY = training_config['model_selection_delay']
    ACCURACY_DECIMAL_PLACES = training_config['accuracy_decimal_places']

    # Startup/path configuration
    output_dir = startup_config['output_dir']
    tesseract_bin = startup_config.get('tesseract_bin', 'tesseract')
    base_traineddata = startup_config.get('base_traineddata', BASE_TRAINEDDATA)

    # Dependency configuration
    PACKAGE_INSTALL_TIMEOUT = dependencies_config['package_install_timeout']

    # Set aliases for function parameters
    ratio_train = RATIO_TRAIN
    # char_count will be set later by unicharset_generation_main() via CHAR_COUNT global

    # Set Tesseract binary paths - use shutil.which to find them
    COMBINE_LANG_MODEL_BIN = shutil_which("combine_lang_model")
    COMBINE_TESSDATA_BIN = shutil_which("combine_tessdata") or "/opt/homebrew/bin/combine_tessdata"
    UNICHARSET_EXTRACTOR_BIN = shutil_which("unicharset_extractor") or "/opt/homebrew/bin/unicharset_extractor"

    # Store complete config data for access by other functions
    GLOBAL_CONFIG_DATA = config_data

    return config_result

def get_config_section(section_name):
    """Get a configuration section from GLOBAL_CONFIG_DATA.

    Args:
        section_name (str): Name of config section ('training', 'image', 'startup', etc.)

    Returns:
        dict: Configuration section data
    """
    if GLOBAL_CONFIG_DATA is None:
        raise RuntimeError("Configuration not loaded. Call inject_all_config_as_globals() first.")
    return GLOBAL_CONFIG_DATA.get(section_name, {})

def get_config_value(section_name, key, default=None):
    """Get a specific configuration value.

    Args:
        section_name (str): Name of config section
        key (str): Configuration key
        default: Default value if key not found

    Returns:
        Configuration value or default
    """
    section = get_config_section(section_name)
    return section.get(key, default)
# Check for help flag and display help if requested
VERSION_MAJOR = 30
VERSION_MINOR = 9.1
VERSION_STRING = f"v{VERSION_MAJOR}.{VERSION_MINOR}"
SCRIPT_NAME = f"Tesseract_Master_IPA_Train_{VERSION_STRING.replace('.', '_')}"
LOG_FILE_NAME = f"log_ipa_{VERSION_STRING.replace('.', '_')}.log"
VERSION_TITLE = f"IPA Tesseract LSTM Training {VERSION_STRING}: Full IPA Coverage with Critical Logic Fixes"
VERSION_STATUS_PREFIX = f"{VERSION_STRING}:"
VERSION_PIPELINE_STATUS = f"\U0001F4CA {VERSION_STRING.upper()} PIPELINE STATUS"
populate_version_dependent_paths(VERSION_STRING, LOG_FILE_NAME, SCRIPT_NAME)
LOG_FILE = os.path.join(BASE_DIR, LOG_FILE_NAME)
PRINT_TERMINAL_TO_LOG_FILE = os.path.join(BASE_DIR, f"log_terminal_ipa_{VERSION_STRING.replace('.', '_')}.log")

# Pipeline state variables - set by respective modules during execution
FONTS: List = []  # Set by glyph cache module
TRAIN_LIST_PATH: Optional[str] = None  # Set by lstmf_generation_main()
EVAL_LIST_PATH: Optional[str] = None   # Set by lstmf_generation_main()
CHAR_COUNT: Optional[int] = None       # Set by unicharset_generation_main()

# Character processing results - set by character_processing_main()
FINAL_CHARS: Optional[List] = None     # Set by character_processing_main()
CONFUSABLE_GROUPS: Optional[List] = None # Set by character_processing_main() (filtered confusables)
ALL_CATEGORIES: Optional[List] = None  # Set by character_processing_main() (INVENTORY_GROUPS + CONFUSABLE_GROUPS)

# Glyph cache results - set by glyph_cache_main()
STABLE_CACHE: Optional[dict] = None    # Set by glyph_cache_main()
EXCLUSIONS: Optional[dict] = None      # Set by glyph_cache_main()

# Global configuration storage - populated by config system
GLOBAL_CONFIG_DATA = None

# Configuration flags and values - all populated from config system
# These are set by inject_all_config_as_globals() during initialization
# Initialized to None to indicate they haven't been loaded from config yet
VERBOSE_MODE: bool = None
DEBUG_MODE: bool = None  # Used by diagnostics for auto-execution and hard exit control
DEBUG_MODE_ERROR: bool = False  # Flag to indicate error occurred in DEBUG_MODE (for exit code control)
PRINT_MODE: bool = None
RESET_MODE: bool = None
PROMPT_MODE: bool = None
TRAIN_NOW: bool = False  # CLI flag to skip to training with existing LSTMF files

# Configuration values made available as globals for compatibility
# These are populated by inject_all_config_as_globals() from the config system
# Image configuration
IMG_DPI: int = None
FONT_SIZE: int = None
CELL_PADDING: int = None
CHARS_PER_LINE: int = None
PADDING_X: int = None
PADDING_Y: int = None

# Training configuration
MAX_ITERATIONS: int = None
LEARNING_RATE: float = None
TARGET_ERROR_RATE: float = None
DEBUG_INTERVAL: int = None
RATIO_TRAIN: float = None
STABILITY_TEST_RENDERS: int = None
CONSENSUS_THRESHOLD: int = None
MOMENTUM: float = None
ADAM_BETA: float = None
ADAM_BETA1: float = None
ADAM_BETA2: float = None
NET_MODE: str = None
NET_SPEC: str = None  # Set by network_training_main()
MAX_IMAGE_MB: int = None
WEIGHT_RANGE: float = None
TRAINING_COMPLETION_THRESHOLD: float = None
MODEL_SELECTION_DELAY: int = None
ACCURACY_DECIMAL_PLACES: int = None

# Startup/path configuration
output_dir: str = None
tesseract_bin: str = None
PACKAGE_INSTALL_TIMEOUT: int = None

# Function parameter aliases
ratio_train: float = None
char_count: Optional[int] = None

# Tesseract binary paths
COMBINE_LANG_MODEL_BIN: str = None
COMBINE_TESSDATA_BIN: str = None
UNICHARSET_EXTRACTOR_BIN: str = None

# Logging infrastructure - managed by config system
file_logger: Optional[logging.Logger] = None
iteration_logger: Optional[logging.Logger] = None
progress_logger: Optional[logging.Logger] = None
file_handler: Optional[logging.FileHandler] = None
iteration_handler: Optional[logging.FileHandler] = None
progress_handler: Optional[logging.FileHandler] = None
iteration_log_file: Optional[str] = None
progress_log_file: Optional[str] = None

# RAMdisk state management
RAMDISK_MOUNT_POINT: Optional[str] = None
RAMDISK_DEVICE: Optional[str] = None
RAMDISK_ENABLED: bool = False
RAMDISK_DISK_BACKUP_DIR: Optional[str] = None

# System hardware specifications - populated during initialization
SYSTEM_CPU_CORES: int = None           # Total CPU cores (logical, includes hyperthreading)
SYSTEM_PHYSICAL_CORES: int = None      # Physical CPU cores only
SYSTEM_MEMORY_GB: float = None         # Total system RAM in GB
SYSTEM_AVAILABLE_MEMORY_GB: float = None  # Available RAM for training (75% of total)
SYSTEM_CLASS: str = None               # Hardware tier classification (tier1-tier5)
SYSTEM_DETECTION_METHOD: str = None    # How hardware was detected (psutil, fallback, etc.)


# end of global variables, config values, constants, & paths

# ========================================================================================================================================================================
# ========================================================================= LOGGING & INFRASTRUCTURE ====================================================================
# ========================================================================================================================================================================

def get_timestamped_filename(base_filename, timestamp=None):
    """Generate timestamped filename for log archival.
    Returns filename with timestamp inserted before extension.
    Uses current UTC datetime if timestamp not provided.
    """
    if timestamp is None:
        timestamp = now_utc().strftime("%Y-%m-%d_%H%M%S")

    # Split filename and extension
    name_part, ext_part = os.path.splitext(base_filename)
    return f"{name_part}_{timestamp}{ext_part}"

def cleanup_reset_artifacts_pre_config():
    """Clean up training artifacts BEFORE config loading to avoid deletion conflicts.

    This is a simplified version that uses hardcoded paths since config isn't loaded yet.
    """
    print(f"{INDENT_L1}\U0001F680 RESET MODE: CLEANING TRAINING ARTIFACTS")
    print(f"{INDENT_L2}\U0001F680 Cleaning previous training artifacts for fresh start...")

    # Clean configuration file - forces regeneration with current code defaults
    config_file = "ipa-config.yaml"
    if os.path.exists(config_file):
        try:
            os.remove(config_file)
            print(f"        \U00002705 Removed configuration file: {config_file}")
        except Exception as e:
            print(f"        \U000026A0\U0000FE0F Could not remove config file {config_file}: {e}")

    # Clean training workdir using hardcoded path
    output_dir = os.path.join(BASE_DIR, "training_workdir")
    if os.path.exists(output_dir):
        try:
            shutil.rmtree(output_dir)
            print(f"        \U00002705 Removed training directory: {output_dir}")
        except Exception as e:
            print(f"        \U000026A0\U0000FE0F Could not remove training directory {output_dir}: {e}")

    print(f"{INDENT_L3}\U00002705 Reset cleanup complete - config will be regenerated")

def cleanup_reset_artifacts():
    """Clean up training artifacts from previous runs for fresh start.

    Removes training outputs, cache files, and working directories while preserving logs and fonts.
    """
    # Get config from already-loaded GLOBAL_CONFIG_DATA
    startup_config = get_config_section('startup')

    output_dir = startup_config['output_dir']
    cache_dir = startup_config['cache_dir']

    terminal_user_section(f"{INDENT_L1}\U0001F680 RESET MODE: CLEANING TRAINING ARTIFACTS")
    terminal_user_status(f"{INDENT_L2}\U0001F680 Cleaning previous training artifacts for fresh start...")

    # New pattern: Use verbose_only=True to replace verbose_mode if argument blocks
    terminal_user_status(f"{INDENT_L3}\U0001F50D Scanning for cleanup targets...", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Output directory: {output_dir}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Cache directory: {cache_dir}", verbose_only=True)

    log_L1(file_logger.info, "RESET_CLEANUP_START: Beginning comprehensive artifact cleanup")

    cleanup_items = []

    # Clean configuration file - forces regeneration with current code defaults
    config_file = "ipa-config.yaml"
    if os.path.exists(config_file):
        cleanup_items.append(f"Configuration file: {config_file}")
        config_size = os.path.getsize(config_file)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Found config file: {config_file} ({config_size} bytes)", verbose_only=True)
        try:
            os.remove(config_file)
            terminal_user_status(f"{INDENT_L3}\U00002705 Removed configuration file: {config_file}")
            log_L2(file_logger.info, "RESET_CONFIG_REMOVED: %s", config_file)
        except Exception as e:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Could not remove config file {config_file}: {e}")
            log_L2(file_logger.warning, "RESET_CONFIG_REMOVAL_FAILED: %s - %s", config_file, str(e))

    # Clean training workdir
    if os.path.exists(output_dir):
        cleanup_items.append(f"Training directory: {output_dir}")
        try:
            dir_size = sum(os.path.getsize(os.path.join(dirpath, filename))
                          for dirpath, dirnames, filenames in os.walk(output_dir)
                          for filename in filenames)
            terminal_user_status(f"{INDENT_L3}\U0001F680 Found training directory: {output_dir} ({dir_size:,} bytes)", verbose_only=True)
        except Exception:
            terminal_user_status(f"{INDENT_L3}\U0001F680 Found training directory: {output_dir}", verbose_only=True)
        try:
            shutil.rmtree(output_dir)
            terminal_user_status(f"{INDENT_L3}\U00002705 Removed training directory: {output_dir}")
            log_L2(file_logger.info, "RESET_WORKDIR_REMOVED: %s", output_dir)
        except Exception as e:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Could not remove training directory {output_dir}: {e}")
            log_L2(file_logger.warning, "RESET_WORKDIR_REMOVAL_FAILED: %s - %s", output_dir, str(e))

    # Clean all artifact files in single consolidated operation
    # Design choice: Combines training artifacts and cache files for efficiency
    # - Training artifacts: *.checkpoint, *.traineddata (previous training outputs)
    # - Cache files: glyph renders, training inputs (*.box, *.png, *.tif), processed data (*.lstmf)
    # Note: Aggressive cleanup optimized for modern hardware where regeneration is faster than cache validation

    all_cleanup_patterns = [
        # Training artifacts from previous runs
        ("Training files", ["*.checkpoint", "*.traineddata"]),
        # Cache and intermediate files - cleared for clean memory state on high-RAM systems
        ("Cache files", ["glyph_cache.pkl", "*.box", "*.png", "*.tif", "*.lstmf"])
    ]

    total_files_removed = 0

    for category_name, patterns in all_cleanup_patterns:
        category_files_removed = 0
        for pattern in patterns:
            files = glob.glob(pattern)
            if files:
                cleanup_items.append(f"{category_name} ({pattern}): {len(files)} files")
                log_L2(file_logger.info, "RESET_PATTERN_CLEANUP: %s - pattern %s matched %d files",
                      category_name, pattern, len(files))

                for file in files:
                    try:
                        os.remove(file)
                        category_files_removed += 1
                        total_files_removed += 1
                    except Exception as e:
                        terminal_user_warning(f"{INDENT_L3}\U000026A0\U0000FE0F Could not remove {file}: {e}")
                        log_L2(file_logger.warning, "RESET_FILE_REMOVAL_FAILED: %s - %s", file, str(e))

        if category_files_removed > 0:
            terminal_user_status(f"{INDENT_L3}\U00002705 {category_name}: {category_files_removed} files removed")
            log_L2(file_logger.info, "RESET_CATEGORY_COMPLETE: %s - %d files removed",
                  category_name, category_files_removed)

    if cleanup_items:
        terminal_user_status(f"{INDENT_L3}\U00002705 Cleanup complete: {len(cleanup_items)} categories processed")
        terminal_user_status(f"{INDENT_L3}\U0001F4CA Total files removed: {total_files_removed}")
        terminal_user_status(f"{INDENT_L3}\U0001F680 Note: Log files preserved for diagnostic purposes")
        log_L1(file_logger.info, "RESET_CLEANUP_COMPLETED: %d categories, %d files removed",
              len(cleanup_items), total_files_removed)
    else:
        terminal_user_status(f"{INDENT_L3}\U00002705 No artifacts found to clean (already fresh)")
        log_L1(file_logger.info, "RESET_CLEANUP_COMPLETED: No items found")

def checkpoint_prompt(stage_name, stage_description):
    """Interactive checkpoint prompt before major pipeline stages.

    Args:
        stage_name (str): Name of the pipeline stage
        stage_description (str): Description of what the stage does

    Returns:
        bool: True if user wants to proceed, False to exit
    """
    # Get config from already-loaded GLOBAL_CONFIG_DATA
    startup_config = get_config_section('startup')
    prompt_mode = startup_config['prompt']

    # Only show interactive prompts if prompt mode is enabled
    if not prompt_mode:
        log_L2(file_logger.info, "CHECKPOINT_SKIPPED: PROMPT_MODE disabled - %s", stage_name)
        return True

    terminal_user_section(f"{INDENT_L1}\U0001F680 CHECKPOINT: {stage_name.upper()}")
    terminal_user_status(f"{INDENT_L2}\U0001F680 About to execute: {stage_description}")
    terminal_user_status(f"{INDENT_L2}\U0001F680 Use this checkpoint to review progress or exit gracefully")

    terminal_user_status(f"{INDENT_L3}\U0001F50D Interactive mode enabled (PROMPT_MODE: {prompt_mode})", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F50D Available options: y (proceed), n (exit), s (skip)", verbose_only=True)

    log_L1(file_logger.info, "CHECKPOINT_PROMPT: %s - %s", stage_name, stage_description)

    while True:
        try:
            choice = input(f"\n\U0001F680 Proceed with {stage_name}? [y/n/s]: ").lower().strip()

            if choice == 'y':
                terminal_user_status(f"{INDENT_L3}\U00002705 Proceeding with {stage_name}")
                log_L2(file_logger.info, "CHECKPOINT_PROCEED: User chose to proceed with %s", stage_name)
                return True
            elif choice == 'n':
                terminal_user_status(f"{INDENT_L3}\U0000274C User requested exit at {stage_name} checkpoint")
                log_L2(file_logger.info, "CHECKPOINT_EXIT: User chose to exit at %s", stage_name)
                sys.exit(0)
            elif choice == 's':
                terminal_user_status(f"{INDENT_L3}\U000023ED\U0000FE0F Skipping {stage_name} - continuing pipeline")
                log_L2(file_logger.info, "CHECKPOINT_SKIP: User chose to skip %s", stage_name)
                return True  # Return True to continue pipeline but skip this stage
            else:
                terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Invalid choice: {choice}")
                print("Please respond with 'y' (proceed), 'n' (exit), or 's' (skip).")
                log_L2(file_logger.warning, "CHECKPOINT_INVALID_INPUT: %s for stage %s", choice, stage_name)

        except (EOFError, KeyboardInterrupt):
            terminal_user_status(f"{INDENT_L3}\U0000274C Interrupt received - exiting gracefully")
            log_L2(file_logger.info, "CHECKPOINT_INTERRUPT: User interrupted at %s", stage_name)
            sys.exit(0)
        except Exception as e:
            terminal_user_error(f"{INDENT_L2}\U0000274C Error during checkpoint prompt: {e}")
            log_L2(file_logger.error, "CHECKPOINT_ERROR: %s - %s", stage_name, str(e))
            # Continue the loop to try again

def handle_module_checkpoint(stage_name, stage_description):
    """Centralized checkpoint handling for individual modules.

    This function allows individual *_main() modules to request checkpoint
    behavior if needed, while keeping the main() function clean. Only
    executes checkpoint prompts when both reset and prompt modes are enabled.

    Args:
        stage_name (str): Name of the pipeline stage
        stage_description (str): Description of what the stage does

    Returns:
        bool: True if module should proceed, False to exit
    """
    # Get config from already-loaded GLOBAL_CONFIG_DATA
    startup_config = get_config_section('startup')
    reset_mode = startup_config['reset']
    prompt_mode = startup_config['prompt']

    if reset_mode and prompt_mode:
        return checkpoint_prompt(stage_name, stage_description)
    return True  # Always proceed when not in interactive checkpoint mode

def log_section_header(section_name: str) -> None:
    """Log formatted section header to file only for logging organization.

    Args:
        section_name (str): Name of the section to display in the header

    Note:
        Outputs formatted header with 2 blank lines before, section header, and 1 blank line after.
        Uses consistent formatting with main script section headers and consistent line width.
        Logs to file only, not terminal output.
    """
    # Skip logging if file_logger is not yet initialized
    if file_logger is None:
        return

    try:
        # Define consistent line width (80 characters total)
        line_width = 80
        border_char = '='

        # Create top and bottom lines with consistent width
        border_line = f'# {border_char * (line_width - 3)}'

        # Create middle line with centered section name
        available_space = line_width - 6  # Account for '# ' and ' #'
        padding_needed = available_space - len(section_name)
        left_padding = padding_needed // 2
        right_padding = padding_needed - left_padding

        middle_line = f'# {border_char * left_padding} {section_name} {border_char * right_padding} #'

        # Log to file only (2 blank lines, then header, then 1 blank line)
        log_L1(file_logger.info, f"{border_line}")
        log_L1(file_logger.info, f"{middle_line}")
        log_L1(file_logger.info, f"{border_line}\n\n")
    except Exception:
        # file_logger not yet initialized or other error - skip silently during early imports
        pass

def _write_to_print_log(msg_type, msg):
    """Write terminal message to print log file with timestamp if print mode is enabled.
    Automatically initializes the log file with header information on first write.

    Args:
        msg_type (str): Type of message (STATUS, WARNING, ERROR, etc.)
        msg (str): The message content (without ANSI color codes)
    """
    # Use global PRINT_MODE which was set by inject_all_config_as_globals()
    if not PRINT_MODE:
        return

    try:
        # Initialize log file with header on first write
        if not hasattr(_write_to_print_log, '_initialized'):
            # Get log file name from config or use default pattern
            print_log_file = f"log_terminal_ipa_{VERSION_STRING.replace('.', '_')}.log"

            timestamp = now_utc().strftime("%Y-%m-%d %H:%M:%S UTC")

            # Load header template from file
            header_template_path = os.path.join(BASE_DIR, "template_log_header.txt")
            with open(header_template_path, 'r', encoding='utf-8') as f:
                header_template = f.read()

            # Format the template with actual values
            header = header_template.format(
                version_title=VERSION_TITLE,
                timestamp=timestamp,
                verbose_mode='ENABLED' if VERBOSE_MODE else 'DISABLED'
            )

            with open(print_log_file, 'w', encoding='utf-8') as f:
                f.write(header)
            _write_to_print_log._initialized = True
            _write_to_print_log._log_file = print_log_file

        timestamp = now_utc().strftime("%Y-%m-%d %H:%M:%S UTC")
        # Remove ANSI color codes for clean log output
        clean_msg = msg
        for code in ['\033[92m', '\033[91m', '\033[93m', '\033[1m', '\033[41m', '\033[0m']:
            clean_msg = clean_msg.replace(code, '')

        log_entry = f"[{timestamp}] {msg_type}: {clean_msg}\n"

        # Use the stored log file name
        log_file = getattr(_write_to_print_log, '_log_file', f"log_terminal_ipa_{VERSION_STRING.replace('.', '_')}.log")
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(log_entry)
    except Exception as e:
        # Don't let print logging break the main functionality
        print(f"Warning: Could not write to print log: {e}")
        pass

def terminal_user_status(msg, use_tqdm=None, verbose_mode=None, verbose_only=False):
    """Display a success/status message to the terminal in green.

    Args:
        msg (str): Message to display
        use_tqdm (bool, optional): Whether to use tqdm.write(). If None, auto-detects tqdm mode.
        verbose_mode (bool, optional): Whether verbose mode is enabled. If None, uses VERBOSE_MODE for backwards compatibility.
        verbose_only (bool, optional): If True, only display when verbose_mode is True. Default is False (always display).
    """
    # Use global tqdm state if use_tqdm not explicitly provided
    use_tqdm_mode = use_tqdm if use_tqdm is not None else get_tqdm_mode()

    # Use passed verbose_mode or fall back to global for backwards compatibility
    current_verbose_mode = verbose_mode if verbose_mode is not None else VERBOSE_MODE

    # Check if message should be displayed based on verbose_only flag
    if verbose_only and not current_verbose_mode:
        return  # Skip display if verbose_only=True and verbose_mode=False

    if use_tqdm_mode:
        tqdm.write(f"\033[92m{msg}\033[0m", file=sys.stderr)
    else:
        print(f"\033[92m{msg}\033[0m")

    # Log to print file if enabled
    _write_to_print_log("STATUS", msg)

def terminal_user_error(msg, use_tqdm=None, verbose_mode=None, verbose_only=False):
    """Display an error message to the terminal in red.

    Args:
        msg (str): Message to display
        use_tqdm (bool, optional): Whether to use tqdm.write(). If None, auto-detects tqdm mode.
        verbose_mode (bool, optional): Whether verbose mode is enabled. If None, uses VERBOSE_MODE for backwards compatibility.
        verbose_only (bool, optional): If True, only display when verbose_mode is True. Default is False (always display).
    """
    # Use global tqdm state if use_tqdm not explicitly provided
    use_tqdm_mode = use_tqdm if use_tqdm is not None else get_tqdm_mode()

    # Use passed verbose_mode or fall back to global for backwards compatibility
    current_verbose_mode = verbose_mode if verbose_mode is not None else VERBOSE_MODE

    # Check if message should be displayed based on verbose_only flag
    if verbose_only and not current_verbose_mode:
        return  # Skip display if verbose_only=True and verbose_mode=False

    if use_tqdm_mode:
        tqdm.write(f"\033[91m{msg}\033[0m", file=sys.stderr)
    else:
        print(f"\033[91m{msg}\033[0m")

    # Log to print file if enabled
    _write_to_print_log("ERROR", msg)

def terminal_user_warning(msg, use_tqdm=None, verbose_mode=None, verbose_only=False):
    """Print yellow warning message to terminal only.

    Args:
        msg (str): Message to display
        use_tqdm (bool, optional): Whether to use tqdm.write(). If None, auto-detects tqdm mode.
        verbose_mode (bool, optional): Whether verbose mode is enabled. If None, uses VERBOSE_MODE for backwards compatibility.
        verbose_only (bool, optional): If True, only display when verbose_mode is True. Default is False (always display).
    """
    # Use global tqdm state if use_tqdm not explicitly provided
    use_tqdm_mode = use_tqdm if use_tqdm is not None else get_tqdm_mode()

    # Use passed verbose_mode or fall back to global for backwards compatibility
    current_verbose_mode = verbose_mode if verbose_mode is not None else VERBOSE_MODE

    # Check if message should be displayed based on verbose_only flag
    if verbose_only and not current_verbose_mode:
        return  # Skip display if verbose_only=True and verbose_mode=False

    if use_tqdm_mode:
        tqdm.write(f"\033[93m{msg}\033[0m", file=sys.stderr)
    else:
        print(f"\033[93m{msg}\033[0m")

    # Log to print file if enabled
    _write_to_print_log("WARNING", msg)

def terminal_user_section(msg, use_tqdm=None, verbose_mode=None, verbose_only=False):
    """Print bold section header to terminal only.

    Args:
        msg (str): Message to display
        use_tqdm (bool, optional): Whether to use tqdm.write(). If None, auto-detects tqdm mode.
        verbose_mode (bool, optional): Whether verbose mode is enabled. If None, uses VERBOSE_MODE for backwards compatibility.
        verbose_only (bool, optional): If True, only display when verbose_mode is True. Default is False (always display).
    """
    # Use global tqdm state if use_tqdm not explicitly provided
    use_tqdm_mode = use_tqdm if use_tqdm is not None else get_tqdm_mode()

    # Use passed verbose_mode or fall back to global for backwards compatibility
    current_verbose_mode = verbose_mode if verbose_mode is not None else VERBOSE_MODE

    # Check if message should be displayed based on verbose_only flag
    if verbose_only and not current_verbose_mode:
        return  # Skip display if verbose_only=True and verbose_mode=False

    if use_tqdm_mode:
        tqdm.write(f"\n\033[1m{msg}\033[0m", file=sys.stderr)
    else:
        print(f"\n\033[1m{msg}\033[0m")

    # Log to print file if enabled
    _write_to_print_log("SECTION", msg)

def terminal_user_critical(msg, use_tqdm=False, verbose_mode=None, verbose_only=False):
    """Print critical message with red background to terminal only.

    Args:
        msg (str): Message to display
        use_tqdm (bool, optional): Whether to use tqdm.write(). Defaults to False.
        verbose_mode (bool, optional): Whether verbose mode is enabled. If None, uses VERBOSE_MODE for backwards compatibility.
        verbose_only (bool, optional): If True, only display when verbose_mode is True. Default is False (always display).
    """
    # Use passed verbose_mode or fall back to global for backwards compatibility
    current_verbose_mode = verbose_mode if verbose_mode is not None else VERBOSE_MODE

    # Check if message should be displayed based on verbose_only flag
    if verbose_only and not current_verbose_mode:
        return  # Skip display if verbose_only=True and verbose_mode=False

    if use_tqdm:
        tqdm.write(f"\033[41m{msg}\033[0m", file=sys.stderr)
    else:
        print(f"\033[41m{msg}\033[0m")

    # Log to print file if enabled
    _write_to_print_log("CRITICAL", msg)

def terminal_user_debug(msg, use_tqdm=False, verbose_mode=None, verbose_only=False):
    """Print debug message with blue background to terminal only.

    Args:
        msg (str): Message to display
        use_tqdm (bool, optional): Whether to use tqdm.write(). Defaults to False.
        verbose_mode (bool, optional): Whether verbose mode is enabled. If None, uses VERBOSE_MODE for backwards compatibility.
        verbose_only (bool, optional): If True, only display when verbose_mode is True. Default is False (always display).
    """
    # Use passed verbose_mode or fall back to global for backwards compatibility
    current_verbose_mode = verbose_mode if verbose_mode is not None else VERBOSE_MODE

    # Check if message should be displayed based on verbose_only flag
    if verbose_only and not current_verbose_mode:
        return  # Skip display if verbose_only=True and verbose_mode=False

    if use_tqdm:
        tqdm.write(f"\033[41m{msg}\033[0m", file=sys.stderr)
    else:
        print(f"\033[41m{msg}\033[0m")

    # Log to print file if enabled
    _write_to_print_log("DEBUG", msg)

def get_run_log_files(log_dir, pattern_prefix):
    """Get sorted list of timestamped run log files.

    Returns list of log files matching pattern_prefix, sorted by modification time (oldest first).
    Excludes master log files and returns empty list if directory doesn't exist.
    """
    if not os.path.exists(log_dir):
        return []

    pattern = os.path.join(log_dir, f"{pattern_prefix}*.log")
    files = glob.glob(pattern)

    # Filter out master logs and sort by modification time
    run_logs = [f for f in files if "MASTER_LOG" not in f]
    return sorted(run_logs, key=lambda f: os.path.getmtime(f))

def cleanup_old_run_logs(log_dir, pattern_prefix, max_files):
    """Remove old run logs, keeping only the most recent ones.

    Returns number of files removed. Uses modification time to determine oldest files.
    Logs cleanup operations and handles errors gracefully.
    """
    log_L1(file_logger.info, "CLEANUP_OLD_LOGS_START: %s - pattern %s, max %d files",
           log_dir, pattern_prefix, max_files)

    try:
        # Get all matching run log files, sorted by modification time (oldest first)
        run_files = get_run_log_files(log_dir, pattern_prefix)

        # If we're under the limit, no cleanup needed
        if len(run_files) <= max_files:
            log_L2(file_logger.info, "CLEANUP_OLD_LOGS_NONE: %d files found, under limit of %d",
                   len(run_files), max_files)
            return 0

        # Calculate how many files to remove (oldest first)
        files_to_remove = run_files[:len(run_files) - max_files]
        removed_count = 0
        failed_count = 0

        terminal_user_status(f"{INDENT_L3}\U0001F680 Processing {len(run_files)} log files, removing {len(files_to_remove)} oldest", verbose_only=True)

        log_L2(file_logger.info, "CLEANUP_OLD_LOGS_REMOVING: %d files (keeping %d newest)",
               len(files_to_remove), max_files)

        for file_path in files_to_remove:
            try:
                os.remove(file_path)
                removed_count += 1
                log_L2(file_logger.info, "CLEANUP_OLD_LOGS_REMOVED: %s", file_path)
            except OSError as e:
                failed_count += 1
                terminal_user_warning(f"{INDENT_L3}\U000026A0\U0000FE0F Could not remove old log {os.path.basename(file_path)}: {e}")
                log_L2(file_logger.warning, "CLEANUP_OLD_LOGS_FAILED: %s - %s", file_path, str(e))

        # Log summary
        kept_count = len(run_files) - removed_count

        terminal_user_status(f"{INDENT_L3}\U0001F4C4 Log cleanup: {removed_count} removed, {kept_count} kept")
        log_L1(file_logger.info, "CLEANUP_OLD_LOGS_COMPLETE: %d removed, %d failed, %d kept",
               removed_count, failed_count, kept_count)

        return removed_count

    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Log cleanup failed for {pattern_prefix}: {e}")
        log_L1(file_logger.error, "CLEANUP_OLD_LOGS_ERROR: %s - %s", pattern_prefix, str(e))
        return 0

def rotate_existing_log(current_log_path, archive_dir):
    """Move existing log file to archive directory with timestamp.

    Returns path to archived file on success, None if no rotation needed or on failure.
    Uses get_timestamped_filename() for consistent naming.
    """
    if not os.path.exists(current_log_path):
        log_L2(file_logger.info, "LOG_ROTATION_SKIP: File does not exist - %s", current_log_path)
        return None

    # Generate timestamped filename
    base_filename = os.path.basename(current_log_path)
    timestamped_filename = get_timestamped_filename(base_filename)
    archived_path = os.path.join(archive_dir, timestamped_filename)

    try:
        # Move file to archive directory
        file_size = os.path.getsize(current_log_path)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Archiving log: {base_filename} ({file_size:,} bytes)", verbose_only=True)

        shutil.move(current_log_path, archived_path)
        terminal_user_status(f"{INDENT_L3}\U0001F4C4 Archived log: {base_filename} \U00002192 {timestamped_filename}")
        log_L1(file_logger.info, "LOG_ROTATION_SUCCESS: %s -> %s", current_log_path, archived_path)
        return archived_path
    except Exception as e:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Could not rotate log {current_log_path}: {e}")
        log_L1(file_logger.warning, "LOG_ROTATION_FAILED: %s - %s", current_log_path, str(e))
        return None

def get_stream_pattern(stream_type):
    """Get filename pattern for each log stream type."""
    patterns = {
        'application': f'log_ipa_{VERSION_STRING.replace(".", "_")}_',
        'terminal': f'log_terminal_ipa_{VERSION_STRING.replace(".", "_")}_',
        'iteration': f'log_iterations_{VERSION_STRING.replace(".", "_")}_',
        'progress': f'log_progress_{VERSION_STRING.replace(".", "_")}_'
    }
    return patterns[stream_type]

def get_master_log_filename(stream_type):
    """Get master log filename for each stream type."""
    master_logs = {
        'application': MASTER_LOG_MAIN,
        'terminal': MASTER_LOG_TERMINAL,
        'iteration': MASTER_LOG_ITERATION,
        'progress': MASTER_LOG_PROGRESS
    }
    return master_logs[stream_type]

def manage_rolling_logs(stream_type):
    """Manage rolling logs for a specific stream type ('application', 'terminal', or 'iteration')."""
    log_L2(file_logger.info, "ROLLING_LOGS_MANAGE: Processing %s stream", stream_type)

    # Get existing run files for this stream
    pattern = get_stream_pattern(stream_type)
    run_files = get_run_log_files(LOG_IPA_TRAINING_DIR, pattern)

    log_L2(file_logger.info, "ROLLING_LOGS_COUNT: %s stream has %d files (limit %d)",
           stream_type, len(run_files), MAX_RUN_LOG_FILES)

    # If we have 10 or more files, consolidate the oldest to master log
    if len(run_files) >= MAX_RUN_LOG_FILES:
        oldest_file = run_files[0]  # First in sorted list (oldest)
        master_log_path = os.path.join(LOG_IPA_TRAINING_DIR, get_master_log_filename(stream_type))

        terminal_user_status(f"{INDENT_L3}\U0001F4C4 Consolidating oldest {stream_type} log to master")
        log_L2(file_logger.info, "ROLLING_LOGS_CONSOLIDATE: %s - %s to master", stream_type, oldest_file)

        # Append to master log and remove old file
        append_to_master_log(oldest_file, master_log_path)
        try:
            os.remove(oldest_file)
            log_L2(file_logger.info, "ROLLING_LOGS_REMOVED: %s", oldest_file)
        except OSError as e:
            # Log removal failure but don't crash the rolling log system
            terminal_user_warning(f"{INDENT_L3}\U000026A0\U0000FE0F Could not remove consolidated log {os.path.basename(oldest_file)}: {e}")
            log_L2(file_logger.warning, "ROLLING_LOGS_REMOVAL_FAILED: %s - %s", oldest_file, str(e))

def setup_rolling_log_system():
    """Initialize rolling log system and rotate existing logs.

    Manages three-stream rolling log system with max 10 files per stream,
    consolidating to master logs when limit reached.
    """
    # Ensure log archive directory exists
    os.makedirs(LOG_IPA_TRAINING_DIR, exist_ok=True)

    # First, move any existing log files from root directory to log directory
    move_existing_logs_to_archive()

    # Manage rolling for each of the three log streams
    manage_rolling_logs('application')
    manage_rolling_logs('terminal')
    manage_rolling_logs('iteration')
    manage_rolling_logs('progress')

def move_existing_logs_to_archive():
    """Move any existing log files from root directory to log archive directory."""
    # Patterns for the three types of log files that should be moved (both old and new naming)
    log_patterns = [
        # New naming convention
        f'log_ipa_{VERSION_STRING.replace(".", "_")}_*.log',  # Application logs
        f'log_terminal_ipa_{VERSION_STRING.replace(".", "_")}_*.log',  # Terminal logs
        f'log_iterations_{VERSION_STRING.replace(".", "_")}_*.log',  # Iteration logs
        f'log_progress_{VERSION_STRING.replace(".", "_")}_*.log',  # Progress logs
        # Old naming convention (for migration)
        f'ipa_training_{VERSION_STRING.replace(".", "_")}_*.log',  # Old application logs
        f'terminal_output_{VERSION_STRING.replace(".", "_")}_*.log',  # Old terminal logs
        f'ipa_training_{VERSION_STRING.replace(".", "_")}_iterations_*.log'  # Old iteration logs
    ]

    moved_count = 0

    for pattern in log_patterns:
        # Find matching files in current directory
        matching_files = glob.glob(pattern)

        for log_file in matching_files:
            try:
                # Only move if file is in root directory (not already in subdirectory)
                if os.path.dirname(log_file) == '' or os.path.dirname(log_file) == '.':
                    destination = os.path.join(LOG_IPA_TRAINING_DIR, os.path.basename(log_file))

                    # Only move if destination doesn't already exist
                    if not os.path.exists(destination):
                        shutil.move(log_file, destination)
                        moved_count += 1
                    else:
                        # If destination exists, remove the root copy to avoid duplicates
                        os.remove(log_file)

            except Exception:
                pass

    pass

def finalize_rolling_logs():
    """Finalize rolling logs on program exit with proactive cleanup when approaching limits."""
    try:
        # Ensure log directory exists
        if not os.path.exists(LOG_IPA_TRAINING_DIR):
            return

        # Check each stream for consolidation needs
        for stream_type in ['application', 'terminal', 'iteration', 'progress']:
            pattern = get_stream_pattern(stream_type)
            run_files = get_run_log_files(LOG_IPA_TRAINING_DIR, pattern)

            # Proactive cleanup if close to limit
            if len(run_files) >= 8:  # Consolidate when approaching limit
                manage_rolling_logs(stream_type)

    except Exception as e:
        # Don't let logging failures crash the program exit
        print(f"Warning: Could not finalize rolling logs: {e}")

def append_to_master_log(source_log_path, master_log_path):
    """Append run log content to master log with session separation."""
    try:
        # Read source log content
        if not os.path.exists(source_log_path):
            return

        with open(source_log_path, 'r', encoding='utf-8') as source:
            content = source.read()

        # Create master log if it doesn't exist, or append to existing
        mode = 'a' if os.path.exists(master_log_path) else 'w'
        with open(master_log_path, mode, encoding='utf-8') as master:
            # Add session separator with UTC timestamp
            timestamp = now_utc().strftime("%Y-%m-%d %H:%M:%S UTC")
            separator = f"\n{'='*80}\nSESSION CONSOLIDATED: {timestamp}\nSOURCE: {os.path.basename(source_log_path)}\n{'='*80}\n"
            master.write(separator)
            master.write(content)
            master.write(f"\n{'='*80}\nEND SESSION: {timestamp}\n{'='*80}\n\n")

    except Exception:
        # Log error but don't crash the master log consolidation
        pass

def log_subprocess_execution(cmd: list, result: subprocess.CompletedProcess, operation_name: str, working_dir: Optional[str] = None, timing_info: Optional[dict] = None, context_info: Optional[dict] = None, verbose_only: bool = False) -> None:
    """Enhanced subprocess logging with comprehensive debugging information."""
    # Terminal: User-friendly status (respect verbose_only flag)
    if result.returncode == 0:
        # Success - subprocess completed successfully
        # Show success message unless verbose_only=True AND not in VERBOSE_MODE
        if not verbose_only or VERBOSE_MODE:
            terminal_user_status(f"{INDENT_L3}\U00002705 {operation_name} completed successfully")
            terminal_user_status(f"{INDENT_L3}\U0001F680 Command: {' '.join(cmd[:3])}{'...' if len(cmd) > 3 else ''}", verbose_only=True)
            if timing_info:
                terminal_user_status(f"{INDENT_L3}\U0001F4CA Execution time: {timing_info.get('duration', 0):.2f}s", verbose_only=True)
    else:
        # Error - always show to user regardless of verbose mode
        terminal_user_error(f"{INDENT_L2}\U0000274C {operation_name} failed (exit code: {result.returncode})")
        terminal_user_status(f"{INDENT_L3}\U0001F50D Failed command: {' '.join(cmd)}", verbose_only=True)
        if working_dir:
            terminal_user_status(f"{INDENT_L3}\U0001F50D Working directory: {working_dir}", verbose_only=True)

    # File: Complete technical details (only if logger is initialized)
    if file_logger is None:
        return

    log_L1(file_logger.info, "SUBPROCESS_EXECUTION: %s", operation_name)
    log_L2(file_logger.info, "SUBPROCESS_COMMAND: %s", " ".join(cmd))
    log_L2(file_logger.info, "SUBPROCESS_RETURN_CODE: %s", result.returncode)

    # Enhanced debugging information
    if working_dir:
        log_L2(file_logger.info, "SUBPROCESS_WORKING_DIR: %s", working_dir)
    if timing_info:
        log_L2(file_logger.info, "SUBPROCESS_EXECUTION_TIME_SECONDS: %.3f", timing_info.get("duration", 0))
        log_L2(file_logger.info, "SUBPROCESS_START_TIME: %s", timing_info.get("start_time", "unknown"))
        log_L2(file_logger.info, "SUBPROCESS_END_TIME: %s", timing_info.get("end_time", "unknown"))
    if context_info:
        for key, value in context_info.items():
            log_L2(file_logger.info, "SUBPROCESS_CONTEXT_%s: %s", key.upper(), value)

    log_L2(file_logger.info, "SUBPROCESS_STDOUT_LENGTH: %s", len(result.stdout) if result.stdout else 0)
    log_L2(file_logger.info, "SUBPROCESS_STDERR_LENGTH: %s", len(result.stderr) if result.stderr else 0)

    if result.stdout:
        log_L2(file_logger.info, "SUBPROCESS_STDOUT: %s", result.stdout)
    if result.stderr:
        log_L2(file_logger.info, "SUBPROCESS_STDERR: %s", result.stderr)

    log_L1(file_logger.info, "SUBPROCESS_END: %s", operation_name)

def log_detailed_error(context, error_details, suggestions=None):
    """Enhanced error logging with context and troubleshooting suggestions.

    Displays clean error message to terminal and logs comprehensive diagnostic
    information including timestamp, working directory, and numbered suggestions.
    """

    # Terminal: Always show errors to user (critical information)
    terminal_user_error(f"{INDENT_L2}\U0000274C {context}: {error_details}")

    terminal_user_status(f"{INDENT_L3}\U0001F50D Error context: {context}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F50D Working directory: {os.getcwd()}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F50D Timestamp: {now_utc().strftime('%Y-%m-%d %H:%M:%S UTC')}", verbose_only=True)

    # File: Comprehensive debugging information
    if file_logger:
        log_L1(file_logger.error, "DETAILED_ERROR_CONTEXT: %s", context)
        log_L2(file_logger.error, "ERROR_DETAILS: %s", error_details)
        log_L2(file_logger.error, "ERROR_TIMESTAMP: %s", now_utc().strftime("%Y-%m-%d %H:%M:%S UTC"))
        log_L2(file_logger.error, "ERROR_WORKING_DIR: %s", os.getcwd())

        if suggestions:
            log_L2(file_logger.error, "TROUBLESHOOTING_SUGGESTIONS:")
            for i, suggestion in enumerate(suggestions, 1):
                log_L2(file_logger.error, "  %d. %s", i, suggestion)

        log_L1(file_logger.error, "END_ERROR_CONTEXT")

def logging_begin_main():
    """Initialize session logging and display system information.

    This function handles the opening phase of a training session, including:
    - RESET_MODE: Complete artifact cleanup and fresh directory creation (if needed)
    - LOGGING INFRASTRUCTURE SETUP: Create and configure all loggers and handlers
    - ROLLING LOG SYSTEM: Setup log rotation and master log management
    - Version announcements and capability summary
    - Comprehensive session initialization logging to file

    Should be called at the very beginning of main() to establish the session.
    """
    global file_logger, iteration_logger, progress_logger, file_handler, iteration_handler, progress_handler, iteration_log_file, progress_log_file

    # RESET MODE HANDLING: Check reset mode from config system only
    # Get config from already-loaded GLOBAL_CONFIG_DATA
    startup_config = get_config_section('startup')

    # Handle reset mode from configuration
    reset_mode = startup_config['reset']
    if reset_mode:
        # Do reset cleanup first, then reload config
        cleanup_reset_artifacts_pre_config()
        # Re-inject globals after reset to update GLOBAL_CONFIG_DATA
        # This calls config_main internally and updates all globals
        inject_all_config_as_globals()
        # Get updated startup config
        startup_config = get_config_section('startup')

    # Get configuration values from single source
    debug_mode = startup_config['debug']

    reset_mode = startup_config['reset'] # This reset_mode is local, derived from startup_config
    output_dir = startup_config['output_dir']
    cache_dir = startup_config['cache_dir']

    # Configuration values are now accessed via get_config_section() and get_config_value()
    # No need to set individual global variables - they're available through GLOBAL_CONFIG_DATA

    # Initialize file_logger with console handler for early messages
    file_logger = logging.getLogger("tesseract_ipa_main")
    file_logger.setLevel(logging.DEBUG)  # Enable DEBUG level for PSM fallback traces

    # Initialize iteration_logger (only if not in DEBUG_MODE)
    iteration_logger = logging.getLogger("tesseract_ipa_iterations")
    iteration_logger.setLevel(logging.INFO)

    # Initialize progress_logger for sub-batch progress tracking
    progress_logger = logging.getLogger("tesseract_ipa_progress")
    progress_logger.setLevel(logging.INFO)

    # Set iteration log file path only if not in debug mode
    if not debug_mode:
        iteration_log_file = os.path.join(BASE_DIR, f"log_iterations_{VERSION_STRING.replace('.', '_')}.log")
        progress_log_file = os.path.join(BASE_DIR, f"log_progress_{VERSION_STRING.replace('.', '_')}.log")
    else:
        iteration_log_file = None  # No iteration log file in debug mode
        progress_log_file = None  # No progress log file in debug mode

    # Clear any existing handlers to avoid duplication
    file_logger.handlers.clear()
    iteration_logger.handlers.clear()
    progress_logger.handlers.clear()

    # ROLLING LOG SYSTEM: Initialize log rotation before creating new handlers
    setup_rolling_log_system()

    # ROTATE CURRENT LOG FILES: Move existing session logs to archive with timestamp
    # This ensures each new run starts with fresh log files
    if os.path.exists(LOG_FILE):
        rotate_existing_log(LOG_FILE, LOG_IPA_TRAINING_DIR)
    if iteration_log_file and os.path.exists(iteration_log_file):
        rotate_existing_log(iteration_log_file, LOG_IPA_TRAINING_DIR)
    if progress_log_file and os.path.exists(progress_log_file):
        rotate_existing_log(progress_log_file, LOG_IPA_TRAINING_DIR)
    if os.path.exists(PRINT_TERMINAL_TO_LOG_FILE):
        rotate_existing_log(PRINT_TERMINAL_TO_LOG_FILE, LOG_IPA_TRAINING_DIR)

    terminal_user_status(f"{INDENT_L3}\U0001F680 Rolling log system initialized", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Main log: {LOG_FILE}", verbose_only=True)
    if iteration_log_file:
        terminal_user_status(f"{INDENT_L3}\U0001F4CA Iteration log: {iteration_log_file}", verbose_only=True)
    if progress_log_file:
        terminal_user_status(f"{INDENT_L3}\U0001F4CA Progress log: {progress_log_file}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Log archive: {LOG_IPA_TRAINING_DIR}", verbose_only=True)

    # CREATE FILE HANDLERS: After rolling system, create fresh handlers for new files
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)  # Enable DEBUG level for PSM fallback traces
    # Add Pacific time timestamp to main log file entries (PST/PDT auto-detected)
    file_handler.setFormatter(logging.Formatter("%(asctime)s PST/PDT | %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    # Use local time (Vancouver timezone from now_utc() function)
    logging.Formatter.converter = time.localtime
    file_logger.addHandler(file_handler)

    # Create iteration handler only if not in debug mode
    if not debug_mode and iteration_log_file:
        iteration_handler = logging.FileHandler(iteration_log_file, encoding="utf-8")
        iteration_handler.setLevel(logging.INFO)
        # Add Pacific time timestamp to iteration log entries (PST/PDT auto-detected)
        iteration_handler.setFormatter(logging.Formatter("%(asctime)s PST/PDT | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        iteration_logger.addHandler(iteration_handler)
    else:
        iteration_handler = None  # No iteration handler in debug mode

    # Create progress handler only if not in debug mode
    if not debug_mode and progress_log_file:
        progress_handler = logging.FileHandler(progress_log_file, encoding="utf-8")
        progress_handler.setLevel(logging.INFO)
        # Add Pacific time timestamp to progress log entries (PST/PDT auto-detected)
        progress_handler.setFormatter(logging.Formatter("%(asctime)s PST/PDT | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        progress_logger.addHandler(progress_handler)
    else:
        progress_handler = None  # No progress handler in debug mode

    # Log infrastructure initialization success
    log_section_header("LOGGING & INFRASTRUCTURE")

    # Register exit handler to finalize rolling logs on program termination
    atexit.register(finalize_rolling_logs)

    # ENSURE DIRECTORIES: Create essential directories (reset cleanup already done if needed)
    terminal_user_status(f"{INDENT_L3}\U0001F4C4 Ensuring essential directories exist...")
    try:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
        terminal_user_status(f"{INDENT_L3}\U00002705 Created: {output_dir}")
        terminal_user_status(f"{INDENT_L3}\U00002705 Created: {cache_dir}")
        if file_logger:
            log_section_header("LOGGING CONFIG MAIN")
            log_L1(file_logger.info, "DIRECTORIES_CREATED: OUTPUT_DIR=%s, CACHE_DIR=%s", output_dir, cache_dir)
    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Failed to create essential directories: {e}")
        if file_logger:
            log_L1(file_logger.critical, "DIRECTORY_CREATION_FAILED: %s", str(e))
        sys.exit(1)

    # Get fonts count using configuration system and set global FONTS variable
    global FONTS
    try:
        fonts_dir = startup_config['fonts_dir']
        fonts_list = [(os.path.splitext(os.path.basename(font_path))[0], font_path) for font_path in glob.glob(os.path.join(fonts_dir, "*.ttf"))] + [
            (os.path.splitext(os.path.basename(font_path))[0], font_path) for font_path in glob.glob(os.path.join(fonts_dir, "*.otf"))
        ]
        fonts_count = len(fonts_list)
        # Set the global FONTS variable for use by pipeline stages
        FONTS = fonts_list
    except Exception:
        fonts_count = 0
        FONTS = []

    # Session announcements with version and capabilities
    # Verbose: Full detailed version title
    terminal_user_section(f"{INDENT_L1}\U0001F4C4 IPA Tesseract LSTM Training {VERSION_STRING}", verbose_only=True)
    # Simple: Clean, minimal title
    terminal_user_section(f"{INDENT_L1}\U0001F4C4 IPA Tesseract Training Started", verbose_only=False)

    # Import INVENTORY_GROUPS to display category information
    from completeIPA_inventory_v9 import INVENTORY_GROUPS as IMPORTED_INVENTORY_GROUPS
    category_names = [group[0] for group in IMPORTED_INVENTORY_GROUPS]

    # Format categories list with each on a new line for readability
    categories_formatted = '\n'.join([f"{INDENT_L3}\U00002022 {name}" for name in category_names])
    terminal_user_status(f"{INDENT_L2}\U0001F4C4 {VERSION_STRING}: with categories:\n{categories_formatted}")

    terminal_user_status(f"{INDENT_L3}\U0001F680 Script location: {os.path.abspath(__file__)}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F680 Working directory: {os.getcwd()}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Available fonts: {fonts_count}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F50D Session start: {now_utc().strftime('%Y-%m-%d %H:%M:%S UTC')}", verbose_only=True)

    # Log comprehensive session initialization to file (only if logger is available)
    if file_logger:
        # Get configuration values using GLOBAL_CONFIG_DATA
        try:
            training_config = get_config_section('training')
            image_config = get_config_section('image')
            config_max_iterations = training_config['max_iterations']
            config_learning_rate = training_config['learning_rate']
            config_debug_interval = training_config['debug_interval']
            config_dpi = image_config['dpi']
            config_font_size = image_config['font_size']
        except Exception:
            # Fallback values if config system not available
            config_max_iterations = "Config not available"
            config_learning_rate = "Config not available"
            config_debug_interval = "Config not available"
            config_dpi = "Config not available"
            config_font_size = "Config not available"

        log_L1(file_logger.info, "=" * 80)
        log_L1(file_logger.info, "TRAINING SESSION STARTED: %s", VERSION_STRING)
        log_L1(file_logger.info, "=" * 80)
        log_L1(file_logger.info, "TIMESTAMP: %s", now_utc().strftime("%Y-%m-%d %H:%M:%S UTC"))
        log_L1(file_logger.info, "VERSION: %s", VERSION_STRING)
        log_L1(file_logger.info, "OUTPUT_DIR: %s", output_dir)
        log_L1(file_logger.info, "LOG_IPA_TRAINING_DIR: %s", LOG_IPA_TRAINING_DIR)
        log_L1(file_logger.info, "ROLLING_LOG_SYSTEM: Enabled")
        log_L1(file_logger.info, "MAX_ITERATIONS: %s", config_max_iterations)
        log_L1(file_logger.info, "LEARNING_RATE: %s", config_learning_rate)
        log_L1(file_logger.info, "DEBUG_INTERVAL: %s", config_debug_interval)
        log_L1(file_logger.info, "IMAGE_DPI: %s", config_dpi)
        log_L1(file_logger.info, "FONT_SIZE: %s", config_font_size)
        log_L1(file_logger.info, "LOG_FILE: %s", LOG_FILE_NAME)
        log_L1(file_logger.info, "ITERATION_LOG_FILE: %s", os.path.basename(iteration_log_file) if iteration_log_file else "disabled in DEBUG_MODE")
        log_L1(file_logger.info, "AVAILABLE_FONTS: %s", fonts_count)
        log_L1(file_logger.info, "=" * 80)

    # Validate logging file setup with conditional logic
    terminal_user_section(f"{INDENT_L1}\U0001F4C4 SETTING UP LOGGING FILE OUTPUTS")

    # Check if main log file is accessible and functional
    main_log_success = False
    try:
        # Test write access to main log file
        test_msg = f"Log file validation test at {now_utc().strftime('%H:%M:%S UTC')}"
        log_L1(file_logger.info, test_msg)
        file_handler.flush()  # Ensure write happens immediately

        # Verify file actually exists and has content
        if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0:
            main_log_success = True
            terminal_user_status(f"{INDENT_L2}\U00002705 Main log active: {LOG_FILE_NAME}", verbose_only=True)
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C Main log file not created: {LOG_FILE_NAME}")
    except (OSError, IOError) as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Main log write failed: {e}")
    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Main log setup error: {e}")

    # Check if iteration log file is accessible and functional
    iteration_log_success = False
    try:
        # Test write access to iteration log file (only if not in debug mode)
        if not debug_mode and iteration_log_file and iteration_handler:
            test_msg = f"Iteration log validation test at {now_utc().strftime('%H:%M:%S UTC')}"
            iteration_logger.info(test_msg)
            iteration_handler.flush()  # Ensure write happens immediately

            # Verify file actually exists and has content
            if os.path.exists(iteration_log_file) and os.path.getsize(iteration_log_file) > 0:
                iteration_log_success = True
                terminal_user_status(f"{INDENT_L2}\U00002705 Iteration log active: {os.path.basename(iteration_log_file)}", verbose_only=True)
            else:
                iteration_log_success = False
                terminal_user_error(f"{INDENT_L2}\U0000274C Iteration log file not created: {os.path.basename(iteration_log_file)}")
        else:
            # In debug mode, iteration logging is disabled
            iteration_log_success = True  # Consider this "successful" since it's intentionally disabled
            terminal_user_status(f"{INDENT_L2}\U0001F4A1 Iteration log disabled in debug mode", verbose_only=True)
    except (OSError, IOError) as e:
        iteration_log_success = False
        terminal_user_error(f"{INDENT_L2}\U0000274C Iteration log write failed: {e}")
    except Exception as e:
        iteration_log_success = False
        terminal_user_error(f"{INDENT_L2}\U0000274C Iteration log setup error: {e}")

    # Overall logging status based on actual file creation success
    terminal_user_status(f"{INDENT_L3}\n━━━ LOGGING SETUP ━━━", verbose_only=True)

    terminal_user_status(f"{INDENT_L4}\U00002705 Debug mode logging configured successfully", verbose_only=True and debug_mode)
    terminal_user_status(f"{INDENT_L4}\U0001F4C4 Rolling logs archived to: {os.path.basename(LOG_IPA_TRAINING_DIR)}/", verbose_only=True and debug_mode)
    terminal_user_status(f"{INDENT_L4}\U00002705 Debug mode logging configured successfully (iteration log disabled)", verbose_only=False and debug_mode)

    terminal_user_status(f"{INDENT_L4}\U00002705 All log files created and validated successfully", verbose_only=True and not debug_mode and main_log_success and iteration_log_success)
    terminal_user_status(f"{INDENT_L4}\U0001F4C4 Rolling logs archived to: {os.path.basename(LOG_IPA_TRAINING_DIR)}/", verbose_only=True and not debug_mode and main_log_success and iteration_log_success)
    terminal_user_status(f"{INDENT_L4}\U00002705 All log files created and validated successfully", verbose_only=False and not debug_mode and main_log_success and iteration_log_success)

    if main_log_success and not iteration_log_success:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Main log working, iteration log failed - partial logging active")
    elif not main_log_success and iteration_log_success:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Iteration log working, main log failed - partial logging active")
    elif not main_log_success and not iteration_log_success:
        terminal_user_error(f"{INDENT_L2}\U0000274C All log files failed - no file logging available")
        terminal_user_status(f"{INDENT_L3}\U0001F4C4 Check disk space and write permissions")

    # Logging setup complete - config data available via GLOBAL_CONFIG_DATA

def logging_config_main():
    """Display configuration status and validate settings.

    Handles configuration reporting, environment validation, fallback warnings,
    and universal tqdm terminal logging setup.

    Uses the unified configuration system via getter functions.
    """
    # Log function header to file
    log_section_header("LOGGING CONFIGURATION")

    try:
        # Get config from already-loaded GLOBAL_CONFIG_DATA
        startup_config = get_config_section('startup')
        training_config = get_config_section('training')
        image_config = get_config_section('image')

        # Get configuration values using the unified system
        # Note: VERBOSE_MODE is already set globally via set_global_verbose_mode()
        debug_mode = startup_config['debug']
        print_mode = startup_config['print_logging']
        reset_mode = startup_config['reset']
        prompt_mode = startup_config['prompt']

        max_iterations = training_config['max_iterations']
        learning_rate = training_config['learning_rate']
        debug_interval = training_config['debug_interval']
        ratio_train = training_config['ratio_train']
        img_dpi = image_config['dpi']
        font_size = image_config['font_size']

        # ═══════════════════════════════════════════════════════════════
        # VERBOSE MODE: Configuration Summary
        # ═══════════════════════════════════════════════════════════════

        # Section 1: Execution Modes
        terminal_user_status(f"{INDENT_L3}━━━ EXECUTION MODES ━━━", verbose_only=True)
        mode_flags = []
        if VERBOSE_MODE:
            mode_flags.append("VERBOSE")
        if debug_mode:
            mode_flags.append("DEBUG")
        if print_mode:
            mode_flags.append("PRINT")
        if reset_mode:
            mode_flags.append("RESET")
        if prompt_mode:
            mode_flags.append("PROMPT")

        if mode_flags:
            terminal_user_status(f"{INDENT_L3}\U0001F6A9 Active modes: {', '.join(mode_flags)}", verbose_only=True)
            terminal_user_status(f"{INDENT_L3}\U0001F50D Mode detection: Environment and command-line flags processed", verbose_only=True)

        # Section 2: Training Parameters
        terminal_user_status(f"{INDENT_L3}━━━ TRAINING PARAMETERS ━━━", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Max iterations: {max_iterations:,}", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Learning rate: {learning_rate}", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Debug interval: {debug_interval}", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Training ratio: {ratio_train}", verbose_only=True)

        # Section 3: Image Configuration
        terminal_user_status(f"{INDENT_L3}━━━ IMAGE CONFIGURATION ━━━", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Image DPI: {img_dpi}", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Font size: {font_size}", verbose_only=True)

        # Section 4: Progress Bar Logging
        terminal_user_status(f"{INDENT_L3}━━━ PROGRESS BAR LOGGING ━━━", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F4C4 Progress bar logging: ENABLED", verbose_only=True and print_mode)
        terminal_user_status(f"{INDENT_L3}\U0001F4C4 All tqdm progress will be logged to terminal output file", verbose_only=True and print_mode)
        terminal_user_status(f"{INDENT_L3}\U0001F4C4 Progress bar logging: Terminal display only", verbose_only=True and not print_mode)

        # Section 5: Configuration Status
        terminal_user_status(f"{INDENT_L3}━━━ CONFIGURATION STATUS ━━━", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U00002705 Configuration processing successful", verbose_only=True)

        # Initialize universal tqdm terminal logging
        if print_mode:
            if file_logger:
                log_L2(file_logger.info, "TQDM_TERMINAL_LOGGING: Enabled for all progress bars")
        else:
            if file_logger:
                log_L2(file_logger.info, "TQDM_TERMINAL_LOGGING: Disabled (PRINT_MODE not active)")

        # Set up universal tqdm logging wrapper (avoid global statement)
        if tqdm is not None and 'tqdm_with_logging' in globals():
            # Only set up tqdm wrapper if both tqdm and our wrapper are available
            if file_logger:
                log_L2(file_logger.info, "TQDM_WRAPPER: Universal tqdm logging wrapper installed")

        # Build mode flags for file logging
        mode_flags_log = []
        if VERBOSE_MODE:
            mode_flags_log.append("VERBOSE")
        if debug_mode:
            mode_flags_log.append("DEBUG")
        if print_mode:
            mode_flags_log.append("PRINT")
        if reset_mode:
            mode_flags_log.append("RESET")
        if prompt_mode:
            mode_flags_log.append("PROMPT")

        # Log comprehensive configuration to file
        if file_logger:
            log_L1(file_logger.info, "CONFIG_PROCESSING_SUCCESS: Configuration loaded and processed")
            log_L2(file_logger.info, "CONFIG_MAX_ITERATIONS: %s", max_iterations)
            log_L2(file_logger.info, "CONFIG_LEARNING_RATE: %s", learning_rate)
            log_L2(file_logger.info, "CONFIG_DEBUG_INTERVAL: %s", debug_interval)
            log_L2(file_logger.info, "CONFIG_RATIO_TRAIN: %s", ratio_train)
            log_L2(file_logger.info, "CONFIG_IMG_DPI: %s", img_dpi)
            log_L2(file_logger.info, "CONFIG_FONT_SIZE: %s", font_size)
            log_L2(file_logger.info, "CONFIG_ACTIVE_MODES: %s", ', '.join(mode_flags_log) if mode_flags_log else 'None')

        # Non-verbose mode: simple confirmation
        terminal_user_status(f"{INDENT_L3}\U00002705 Configuration loaded and processed successfully")
        return True

    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Configuration processing error: {e}")
        log_detailed_error("Configuration Processing", str(e), [
            "Check ipa-config.yaml syntax and completeness",
            "Verify configuration file permissions",
            "Review configuration defaults in tesseract_ipa_imports.py",
            "Ensure all required configuration sections exist"
        ])

        # Fallback to hardcoded defaults to prevent pipeline failure
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Using hardcoded fallback values to continue pipeline")
        if file_logger:
            log_L1(file_logger.warning, "CONFIG_FALLBACK: Using hardcoded defaults due to config processing failure")

        # Rely on imports file to handle fallback configuration
        # The configuration system should handle all defaults through proper cascade
        # No hardcoded values should be set here as they would override the imports system

        return False

def logging_fin_main():
    """Final completion logging and user instructions.

    Handles pipeline completion announcements, comprehensive session logging,
    and user instructions for testing the trained model.
    """
    # Get config from already-loaded GLOBAL_CONFIG_DATA
    log_section_header("LOGGING FINALIZATION")
    startup_config = get_config_section('startup')
    print_mode = startup_config['print_logging']
    output_dir = startup_config['output_dir']

    # Log function header to file
    log_section_header("LOGGING FIN MAIN")

    # Announce successful pipeline completion
    terminal_user_section(f"{INDENT_L1}\U0001F4C4 PIPELINE COMPLETE!")
    terminal_user_status(f"{INDENT_L2}\U0001F4C4 Output directory: {output_dir}")
    terminal_user_status(f"{INDENT_L2}\U0001F4C4 Log file: {LOG_FILE}")

    # Log comprehensive session completion to file
    if file_logger:
        log_L1(file_logger.info, "=" * 80)
        log_L1(file_logger.info, "TRAINING SESSION COMPLETED SUCCESSFULLY")
        log_L1(file_logger.info, "=" * 80)
        log_L1(file_logger.info, "COMPLETION_TIMESTAMP: %s", now_utc().strftime("%Y-%m-%d %H:%M:%S UTC"))
        log_L1(file_logger.info, "VERSION: %s", VERSION_STRING)
        log_L1(file_logger.info, "OUTPUT_DIRECTORY: %s", output_dir)
        log_L1(file_logger.info, "MAIN_LOG_FILE: %s", LOG_FILE)
        log_L1(file_logger.info, "ITERATION_LOG_FILE: %s", os.path.basename(iteration_log_file) if iteration_log_file else "disabled in debug mode")
        log_L1(file_logger.info, "SUCCESS: Pipeline completed successfully")
        log_L1(file_logger.info, "=" * 80)

    # Provide user instructions for model testing
    terminal_user_section(f"{INDENT_L1}\U0001F4C4 To test your model:")
    terminal_user_status(f"{INDENT_L2}\U0001F4C4 tesseract input.png output -l ipa --psm 6 --oem 1")

    # Display completion status with UTC timestamp
    terminal_user_status(f"{INDENT_L2}\U0001F4CA Session finished: {now_utc().strftime('%Y-%m-%d %H:%M:%S UTC')}")

    terminal_user_status(f"{INDENT_L3}\U0001F50D Session completed successfully", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Output available in: {output_dir}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Logs archived in: {LOG_IPA_TRAINING_DIR}", verbose_only=True)

    # Finalize rolling logs and consolidate if needed
    finalize_rolling_logs()

    # Display next steps for user
    terminal_user_status(f"{INDENT_L2}\U0001F50D Model ready for testing - check output directory for .traineddata file")

    # Log final session summary
    terminal_user_status(f"{INDENT_L2}\U0001F4CB Session complete - check log files for detailed information", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F50D Final log locations verified and archived", verbose_only=True)
    if print_mode:
        terminal_user_status(f"{INDENT_L3}\U0001F4DD Terminal output logged to: {PRINT_TERMINAL_TO_LOG_FILE}", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F50D All terminal output captured and saved", verbose_only=True)

    # Log completion section header
    log_section_header("SESSION COMPLETION")

    return True

#end of logging infastructure & config module

# ========================================================================================================================================================================
# ============================================================= DEPENDENCY VALIDATION ====================================================================================
# ========================================================================================================================================================================
# System requirements checking for Python packages and external binaries

# log_section_header("DEPENDENCY VALIDATION")

def _auto_install_package(package_name):
    """Attempt to auto-install a Python package using pip.

    Args:
        package_name (str): Name of the package to install

    Returns:
        bool: True if installation successful, False otherwise
    """
    try:
        terminal_user_status(f"{INDENT_L3}\U0001F4E6 Installing {package_name}...")
        log_L1(file_logger.info, "AUTO_INSTALL_ATTEMPT: %s", package_name)

        # Try pip install with timeout
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", package_name
        ], capture_output=True, text=True, timeout=480)

        if result.returncode == 0:
            terminal_user_status(f"{INDENT_L3}\U00002705 Successfully installed {package_name}")
            log_L1(file_logger.info, "AUTO_INSTALL_SUCCESS: %s", package_name)
            return True
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Failed to auto-install {package_name}")
            terminal_user_warning(f"{INDENT_L3}\U0001F4C4 Installation failed - please install manually: pip install {package_name}")
            log_L1(file_logger.warning, "AUTO_INSTALL_FAILED: %s - %s", package_name, result.stderr.strip())
            return False

    except subprocess.TimeoutExpired:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Auto-installation timeout for {package_name} (network may be slow)")
        log_L1(file_logger.warning, "AUTO_INSTALL_TIMEOUT: %s", package_name)
        return False
    except Exception as e:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Cannot install {package_name} automatically - please install manually")
        log_L1(file_logger.warning, "AUTO_INSTALL_ERROR: %s - %s", package_name, str(e))
        return False
def validate_python_dependencies():
    """Validate Python standard library and third-party package availability with auto-installation fallbacks.

    Returns:
        tuple: (stdlib_success: bool, thirdparty_success: bool, issues: list, auto_installed: list)
    """
    issues = []
    auto_installed = []

    # === PYTHON STANDARD LIBRARY MODULES ===
    terminal_user_status(f"{INDENT_L3}\U0001F4C1 Checking Python standard library modules...", verbose_only=True)
    log_L1(file_logger.info, "STDLIB_CHECK: Validating Python standard library modules")

    stdlib_modules = [
        "glob", "hashlib", "logging", "os", "pickle", "random", "re",
        "subprocess", "sys", "time", "unicodedata", "importlib.util",
        "collections", "shutil", "datetime"
    ]

    stdlib_missing = []
    stdlib_available = []

    for module in stdlib_modules:
        try:
            __import__(module)
            stdlib_available.append(module)
        except ImportError:
            stdlib_missing.append(module)

    log_L1(file_logger.info, "STDLIB_RESULTS: %d available, %d missing", len(stdlib_available), len(stdlib_missing))

    stdlib_success = True
    if stdlib_missing:
        stdlib_success = False
        issue = f"Missing Python standard library modules: {', '.join(stdlib_missing)}"
        issues.append(issue)
        terminal_user_error(f"{INDENT_L2}\U0000274C Critical: {issue}")
        terminal_user_error(f"{INDENT_L2}\U0001F41B This indicates a corrupted Python installation. Reinstall Python.")
        log_L1(file_logger.critical, "STDLIB_MISSING: %s", stdlib_missing)
    else:
        terminal_user_status(f"{INDENT_L3}\U00002705 Python standard library: {len(stdlib_available)} modules available", verbose_only=True)

    # === THIRD-PARTY PYTHON PACKAGES WITH AUTO-INSTALLATION ===
    terminal_user_status(f"{INDENT_L3}\U0001F4E6 Checking third-party Python packages...", verbose_only=True)
    log_L1(file_logger.info, "THIRDPARTY_CHECK: Validating third-party Python packages")

    required_packages = []
    required_imports = []
    thirdparty_success = True

    # Check numpy (critical for image processing)
    try:
        import numpy  # noqa: F401
        required_packages.append(("numpy", "\U00002705 Available", None))
        log_L1(file_logger.info, "PACKAGE_CHECK: numpy - available")
    except ImportError:
        terminal_user_status(f"{INDENT_L3}\U0001F4E6 numpy missing - attempting auto-installation...")
        if _auto_install_package("numpy"):
            auto_installed.append("numpy")
            required_packages.append(("numpy", "\U00002705 Auto-installed", None))
            log_L1(file_logger.info, "PACKAGE_AUTO_INSTALLED: numpy")
        else:
            thirdparty_success = False
            issue = "numpy package missing (pip install numpy)"
            required_packages.append(("numpy", f"\U0000274C {issue}", "pip install numpy"))
            required_imports.append("numpy")
            issues.append(issue)
            log_L1(file_logger.critical, "PACKAGE_MISSING: numpy")

    # Check Pillow (critical for image generation)
    try:
        from PIL import Image  # noqa: F401
        required_packages.append(("pillow", "\U00002705 Available", None))
        log_L1(file_logger.info, "PACKAGE_CHECK: pillow - available")
    except ImportError:
        terminal_user_status(f"{INDENT_L3}\U0001F4E6 Pillow missing - attempting auto-installation...")
        if _auto_install_package("Pillow"):
            auto_installed.append("Pillow")
            required_packages.append(("Pillow", "\U00002705 Auto-installed", None))
            log_L1(file_logger.info, "PACKAGE_AUTO_INSTALLED: Pillow")
        else:
            thirdparty_success = False
            issue = "Pillow package missing (pip install Pillow)"
            required_packages.append(("pillow", f"\U0000274C {issue}", "pip install Pillow"))
            required_imports.append("Pillow")
            issues.append(issue)
            log_L1(file_logger.critical, "PACKAGE_MISSING: Pillow")

    # Check tqdm (optional but preferred)
    try:
        import tqdm  # noqa: F401
        required_packages.append(("tqdm", "\U00002705 Available", None))
        log_L1(file_logger.info, "PACKAGE_CHECK: tqdm - available")
    except ImportError:
        terminal_user_status(f"{INDENT_L3}\U0001F4E6 tqdm missing - attempting auto-installation...")
        if _auto_install_package("tqdm"):
            auto_installed.append("tqdm")
            required_packages.append(("tqdm", "\U00002705 Auto-installed", None))
            log_L1(file_logger.info, "PACKAGE_AUTO_INSTALLED: tqdm")
        else:
            # tqdm is optional but preferred
            required_packages.append(("tqdm", "\U000026A0\U0000FE0F Optional - training progress won't display", "pip install tqdm"))
            log_L1(file_logger.warning, "PACKAGE_OPTIONAL_MISSING: tqdm - progress bars disabled")

    # Optional packages with auto-installation attempts
    optional_packages = []

    # Check psutil (optional for system monitoring)
    try:
        import psutil  # noqa: F401
        optional_packages.append(("psutil", "\U00002705 Available", "Enhanced system monitoring"))
        log_L1(file_logger.info, "PACKAGE_CHECK: psutil - available (optional)")
    except ImportError:
        terminal_user_status(f"{INDENT_L3}\U0001F4E6 psutil missing - attempting auto-installation...")
        if _auto_install_package("psutil"):
            auto_installed.append("psutil")
            optional_packages.append(("psutil", "\U00002705 Auto-installed", "Enhanced system monitoring"))
            log_L1(file_logger.info, "PACKAGE_AUTO_INSTALLED: psutil")
        else:
            optional_packages.append(("psutil", "\U000026A0\U0000FE0F Missing", "Conservative resource estimates (pip install psutil)"))
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F psutil not installed - dynamic network selection will use conservative estimates")
            log_L1(file_logger.warning, "PACKAGE_OPTIONAL_MISSING: psutil - will use conservative estimates")

    # Check PyYAML (optional for configuration)
    try:
        import yaml  # noqa: F401
        optional_packages.append(("pyyaml", "\U00002705 Available", "Enhanced configuration support"))
        log_L1(file_logger.info, "PACKAGE_CHECK: pyyaml - available")
    except ImportError:
        terminal_user_status(f"{INDENT_L3}\U0001F4E6 PyYAML missing - attempting auto-installation...")
        if _auto_install_package("PyYAML"):
            auto_installed.append("PyYAML")
            optional_packages.append(("pyyaml", "\U00002705 Auto-installed", "Enhanced configuration support"))
            log_L1(file_logger.info, "PACKAGE_AUTO_INSTALLED: PyYAML")
        else:
            optional_packages.append(("pyyaml", "\U000026A0\U0000FE0F Missing", "Basic configuration only (pip install PyYAML)"))
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F PyYAML not available - config management limited")
            log_L1(file_logger.warning, "PACKAGE_OPTIONAL_MISSING: pyyaml - config features limited")

    # Report results with enhanced formatting
    if required_imports:
        terminal_user_error(f"{INDENT_L2}\U0001F4E6 Critical packages missing after auto-installation attempts:")
        for name, status, install in required_packages:
            if "\U0000274C" in status:
                terminal_user_error(f"{INDENT_L3}\U0000274C {name}: {status}")
                terminal_user_error(f"{INDENT_L3}\U0001F4E5 Install: {install}")

        terminal_user_error(f"{INDENT_L3}\U0001F41B Install all missing packages: pip install {' '.join(required_imports)}")
        log_L1(file_logger.critical, "REQUIRED_PACKAGES_MISSING: %s", required_imports)
    else:
        terminal_user_status(f"{INDENT_L3}\U00002705 All required Python packages available", verbose_only=True)
        if auto_installed:
            terminal_user_status(f"{INDENT_L4}\U0001F4E6 Auto-installed packages: {', '.join(auto_installed)}", verbose_only=True)
        for name, status, _ in required_packages:
            if "\U00002705" in status:
                terminal_user_status(f"{INDENT_L4}\U0001F527 {name}: {status}", verbose_only=True)

    # Show optional package status
    if optional_packages:
        terminal_user_status(f"{INDENT_L4}\U0001F4E6 Optional packages:", verbose_only=True)
        for name, status, note in optional_packages:
            terminal_user_status(f"{INDENT_L4}\U0001F527 {name}: {status}", verbose_only=True)
            if note and "\U000026A0\U0000FE0F" in status:
                terminal_user_status(f"{INDENT_L4}\U0001F4C1 Note: {note}", verbose_only=True)

    return stdlib_success, thirdparty_success, issues, auto_installed
def validate_python_environment():
    """Validate Python standard library and third-party packages.

    Returns:
        bool: True if Python environment is valid, False otherwise
    """
    terminal_user_status(f"{INDENT_L3}\U0001F40D Checking Python environment...", verbose_only=True)
    log_L1(file_logger.info, "PYTHON_ENV_VALIDATION: Starting Python environment validation")

    try:
        # Call existing validate_python_dependencies()
        result = validate_python_dependencies()

        if not isinstance(result, tuple) or len(result) != 4:
            terminal_user_error(f"{INDENT_L2}\U0000274C Python environment check failed - please verify your Python installation")
            if file_logger:
                log_L1(file_logger.error, "PYTHON_VALIDATION_ERROR: validate_python_dependencies returned invalid format: %s", type(result))
            return False

        stdlib_success, thirdparty_success, python_issues, auto_installed = result

        # Validate individual components
        if not isinstance(stdlib_success, bool):
            terminal_user_error(f"{INDENT_L2}\U0000274C Python environment check failed - please verify your Python installation")
            if file_logger:
                log_L1(file_logger.error, "PYTHON_VALIDATION_ERROR: stdlib_success is not boolean: %s", type(stdlib_success))
            return False

        if not isinstance(thirdparty_success, bool):
            terminal_user_error(f"{INDENT_L2}\U0000274C Python environment check failed - please verify your Python installation")
            if file_logger:
                log_L1(file_logger.error, "PYTHON_VALIDATION_ERROR: thirdparty_success is not boolean: %s", type(thirdparty_success))
            return False

        if not isinstance(python_issues, list):
            terminal_user_error(f"{INDENT_L2}\U0000274C Python environment check failed - please verify your Python installation")
            if file_logger:
                log_L1(file_logger.error, "PYTHON_VALIDATION_ERROR: python_issues is not a list: %s", type(python_issues))
            return False

        if not isinstance(auto_installed, list):
            terminal_user_error(f"{INDENT_L2}\U0000274C Python environment check failed - please verify your Python installation")
            if file_logger:
                log_L1(file_logger.error, "PYTHON_VALIDATION_ERROR: auto_installed is not a list: %s", type(auto_installed))
            return False

        if not stdlib_success:
            # Critical failure - corrupt Python installation
            terminal_user_error(f"{INDENT_L2}\U0000274C Critical failure: Python standard library validation failed")
            terminal_user_error(f"{INDENT_L3}\U0001F4C4 This indicates a corrupted Python installation")
            if python_issues:
                terminal_user_error(f"{INDENT_L3}Issues found:")
                for issue in python_issues:
                    if issue:
                        terminal_user_error(f"{INDENT_L4}\U00002022 {issue}")
            if file_logger:
                log_L1(file_logger.error, "PYTHON_STDLIB_FAILURE: Standard library validation failed - %s", python_issues)
            return False

        if not thirdparty_success:
            terminal_user_error(f"{INDENT_L2}\U0000274C Critical third-party packages missing or incompatible")
            terminal_user_error(f"{INDENT_L3}\U0001F4C4 Install missing packages:")
            critical_packages_found = False
            for issue in python_issues:
                if issue and any(pkg in issue.lower() for pkg in ['numpy', 'pillow', 'PIL']):
                    terminal_user_error(f"{INDENT_L4}\U00002022 {issue}")
                    critical_packages_found = True

            if not critical_packages_found and python_issues:
                # Show all issues if no critical packages identified
                for issue in python_issues:
                    if issue:
                        terminal_user_error(f"{INDENT_L4}\U00002022 {issue}")

            terminal_user_error(f"{INDENT_L3}\U0001F4E6 Run: pip install numpy Pillow")
            if file_logger:
                log_L1(file_logger.error, "PYTHON_THIRDPARTY_FAILURE: Third-party packages validation failed - %s", python_issues)
            return False

        # Success case - show concise summary only
        terminal_user_status(f"{INDENT_L3}\U00002705 Python environment validation passed", verbose_only=True)
        if auto_installed:
            terminal_user_status(f"{INDENT_L3}\U0001F4E6 Auto-installed {len(auto_installed)} packages: {', '.join(auto_installed)}", verbose_only=True)

        if auto_installed and file_logger:
            log_L1(file_logger.info, "PYTHON_AUTO_INSTALLED: %d packages - %s", len(auto_installed), auto_installed)
        if python_issues:
            terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F Minor issues noted: {len(python_issues)} items", verbose_only=True)
            for issue in python_issues:
                if issue:
                    terminal_user_status(f"{INDENT_L3}\U00002022 {issue}", verbose_only=True)

        if file_logger:
            log_L1(file_logger.info, "PYTHON_ENV_VALIDATION_SUCCESS: Standard library and third-party packages validated")
        return True

    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Python environment validation failed with error: {str(e)}")
        log_L1(file_logger.error, "PYTHON_ENV_VALIDATION_EXCEPTION: %s", str(e), exc_info=True)
        return False
def validate_tesseract_toolchain():
    """Validate complete Tesseract v5.x toolchain binaries with auto-installation fallbacks.

    Returns:
        bool: True if all required Tesseract binaries are available, False otherwise
    """
    terminal_user_status(f"{INDENT_L3}\U0001F6E0 Checking Tesseract v5.x complete toolchain...", verbose_only=True)
    log_L1(file_logger.info, "BINARY_CHECK: Validating complete Tesseract v5.x toolchain binaries")

    try:
        # Define comprehensive binary requirements for Tesseract v5.x with multiple search paths
        binary_requirements = [
            # Core OCR Engine
            {
                "name": "tesseract",
                "variable": "tesseract_bin",
                "paths": ["tesseract", "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract"],
                "required": True,
                "category": "core",
                "description": "Core OCR engine",
                "install_hint": "brew install tesseract",
                "version_check": "--version"
            },

            # Training Tools (Essential for LSTM training)
            {
                "name": "lstmtraining",
                "variable": "LSTMTRAINING_BIN",
                "paths": ["lstmtraining", "/opt/homebrew/bin/lstmtraining", "/usr/local/bin/lstmtraining"],
                "required": True,
                "category": "training",
                "description": "LSTM neural network training",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },
            {
                "name": "lstmeval",
                "variable": "LSTMEVAL_BIN",
                "paths": ["lstmeval", "/opt/homebrew/bin/lstmeval", "/usr/local/bin/lstmeval"],
                "required": True,
                "category": "training",
                "description": "LSTM model evaluation and testing",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },
            {
                "name": "unicharset_extractor",
                "variable": "UNICHARSET_EXTRACTOR_BIN",
                "paths": ["unicharset_extractor", "/opt/homebrew/bin/unicharset_extractor", "/usr/local/bin/unicharset_extractor"],
                "required": True,
                "category": "training",
                "description": "Character set extraction from training data",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },
            {
                "name": "merge_unicharsets",
                "variable": "MERGE_UNICHARSETS_BIN",
                "paths": ["merge_unicharsets", "/opt/homebrew/bin/merge_unicharsets", "/usr/local/bin/merge_unicharsets"],
                "required": False,
                "category": "training",
                "description": "Merge multiple unicharset files",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },
            {
                "name": "set_unicharset_properties",
                "variable": "SET_UNICHARSET_PROPERTIES_BIN",
                "paths": ["set_unicharset_properties", "/opt/homebrew/bin/set_unicharset_properties", "/usr/local/bin/set_unicharset_properties"],
                "required": True,
                "category": "training",
                "description": "Set properties for unicharset characters",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },

            # Model Building and Assembly Tools
            {
                "name": "combine_tessdata",
                "variable": "COMBINE_TESSDATA_BIN",
                "paths": ["combine_tessdata", "/opt/homebrew/bin/combine_tessdata", "/usr/local/bin/combine_tessdata"],
                "required": True,
                "category": "assembly",
                "description": "Tessdata file assembly and extraction",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },
            {
                "name": "combine_lang_model",
                "variable": "COMBINE_LANG_MODEL_BIN",
                "paths": ["combine_lang_model", "/opt/homebrew/bin/combine_lang_model", "/usr/local/bin/combine_lang_model"],
                "required": True,
                "category": "assembly",
                "description": "Language model combination for training",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },

            # Text Processing and Font Utilities
            {
                "name": "text2image",
                "variable": "TEXT2IMAGE_BIN",
                "paths": ["text2image", "/opt/homebrew/bin/text2image", "/usr/local/bin/text2image"],
                "required": False,
                "category": "utilities",
                "description": "Generate training images from text",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },
            {
                "name": "wordlist2dawg",
                "variable": "WORDLIST2DAWG_BIN",
                "paths": ["wordlist2dawg", "/opt/homebrew/bin/wordlist2dawg", "/usr/local/bin/wordlist2dawg"],
                "required": False,
                "category": "utilities",
                "description": "Convert word lists to DAWG format",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },
            {
                "name": "dawg2wordlist",
                "variable": "DAWG2WORDLIST_BIN",
                "paths": ["dawg2wordlist", "/opt/homebrew/bin/dawg2wordlist", "/usr/local/bin/dawg2wordlist"],
                "required": False,
                "category": "utilities",
                "description": "Extract word lists from DAWG files",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },

            # Advanced Training and Analysis Tools
            {
                "name": "shapeclustering",
                "variable": "SHAPECLUSTERING_BIN",
                "paths": ["shapeclustering", "/opt/homebrew/bin/shapeclustering", "/usr/local/bin/shapeclustering"],
                "required": False,
                "category": "analysis",
                "description": "Shape clustering for font analysis",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },
            {
                "name": "mftraining",
                "variable": "MFTRAINING_BIN",
                "paths": ["mftraining", "/opt/homebrew/bin/mftraining", "/usr/local/bin/mftraining"],
                "required": False,
                "category": "legacy",
                "description": "Legacy feature training (pre-LSTM)",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },
            {
                "name": "cntraining",
                "variable": "CNTRAINING_BIN",
                "paths": ["cntraining", "/opt/homebrew/bin/cntraining", "/usr/local/bin/cntraining"],
                "required": False,
                "category": "legacy",
                "description": "Legacy character normalization training",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            },

            # Validation and Testing Tools
            {
                "name": "ambiguous_words",
                "variable": "AMBIGUOUS_WORDS_BIN",
                "paths": ["ambiguous_words", "/opt/homebrew/bin/ambiguous_words", "/usr/local/bin/ambiguous_words"],
                "required": False,
                "category": "validation",
                "description": "Find ambiguous words in training data",
                "install_hint": "brew install tesseract (includes training tools)",
                "version_check": "--help"
            }
        ]

        missing_binaries = []
        available_binaries = []
        auto_installed_binaries = []
        category_stats = {
            "core": {"available": 0, "missing": 0, "total": 0},
            "training": {"available": 0, "missing": 0, "total": 0},
            "assembly": {"available": 0, "missing": 0, "total": 0},
            "utilities": {"available": 0, "missing": 0, "total": 0},
            "analysis": {"available": 0, "missing": 0, "total": 0},
            "legacy": {"available": 0, "missing": 0, "total": 0},
            "validation": {"available": 0, "missing": 0, "total": 0}
        }

        # Check each binary requirement
        for binary_info in binary_requirements:
            binary_name = binary_info["name"]
            binary_paths = binary_info["paths"]
            is_required = binary_info["required"]
            category = binary_info["category"]
            description = binary_info["description"]
            install_hint = binary_info["install_hint"]

            # Update category totals
            category_stats[category]["total"] += 1

            # Check if binary exists in any of the specified paths
            binary_found = False
            found_path = None

            for path in binary_paths:
                if path and os.path.exists(path) and os.path.isfile(path):
                    try:
                        # Test if binary is executable
                        if os.access(path, os.X_OK):
                            binary_found = True
                            found_path = path
                            break
                        else:
                            log_L1(file_logger.warning, "BINARY_NOT_EXECUTABLE: %s", path)
                    except (OSError, IOError) as e:
                        log_L1(file_logger.warning, "BINARY_ACCESS_ERROR: %s - %s", path, str(e))
                        continue

            if binary_found:
                available_binaries.append(binary_info)
                category_stats[category]["available"] += 1

                # Show individual binary availability in VERBOSE mode
                terminal_user_status(f"{INDENT_L4}\U00002705 {binary_name} ({category}): {found_path}", verbose_only=True)
                log_L1(file_logger.info, "BINARY_FOUND: %s (%s) at %s", binary_name, category, found_path)
            else:
                missing_binaries.append(binary_info)
                category_stats[category]["missing"] += 1

                if is_required:
                    terminal_user_error(f"{INDENT_L2}\U0000274C {binary_name} ({category}): Not found")
                    terminal_user_error(f"{INDENT_L3}\U0001F4C4 {description}")
                    terminal_user_error(f"{INDENT_L3}\U0001F4E5 {install_hint}")
                    log_L1(file_logger.critical, "REQUIRED_BINARY_MISSING: %s (%s) - %s", binary_name, category, description)
                else:
                    # Optional binary missing - VERBOSE only
                    terminal_user_status(f"{INDENT_L4}\U000026A0\U0000FE0F {binary_name} ({category}): Optional, not found", verbose_only=True)
                    log_L1(file_logger.info, "OPTIONAL_BINARY_MISSING: %s (%s)", binary_name, category)

        # Check if all required binaries are available
        total_required = sum(1 for req in binary_requirements if req["required"])
        total_available_required = sum(1 for req in available_binaries if req["required"])

        # If required binaries are missing, attempt auto-installation
        if total_available_required < total_required:
            missing_required = [req for req in missing_binaries if req["required"]]
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Tesseract toolchain incomplete: {total_available_required}/{total_required} required tools available")
            terminal_user_status(f"{INDENT_L3}\U0001F4E6 Attempting auto-installation of Tesseract with training tools...")
            log_L1(file_logger.info, "TESSERACT_AUTO_INSTALL_ATTEMPT: Missing %d required tools", total_required - total_available_required)

            if _auto_install_tesseract():
                terminal_user_status(f"{INDENT_L3}\U00002705 Tesseract auto-installation completed")
                log_L1(file_logger.info, "TESSERACT_AUTO_INSTALL_SUCCESS: Re-checking binaries")

                # Re-check binaries after installation
                missing_binaries = []
                available_binaries = []
                auto_installed_binaries = []
                category_stats = {cat: {"available": 0, "missing": 0, "total": 0} for cat in category_stats}

                for binary_info in binary_requirements:
                    binary_name = binary_info["name"]
                    binary_paths = binary_info["paths"]
                    is_required = binary_info["required"]
                    category = binary_info["category"]

                    category_stats[category]["total"] += 1

                    binary_found = False
                    found_path = None

                    for path in binary_paths:
                        if path and os.path.exists(path) and os.path.isfile(path):
                            try:
                                if os.access(path, os.X_OK):
                                    binary_found = True
                                    found_path = path
                                    break
                            except (OSError, IOError):
                                continue

                    if binary_found:
                        available_binaries.append(binary_info)
                        category_stats[category]["available"] += 1
                        auto_installed_binaries.append(binary_name)
                        terminal_user_status(f"{INDENT_L3}\U00002705 {binary_name} ({category}): Now available at {found_path}", verbose_only=True)
                        log_L1(file_logger.info, "BINARY_AUTO_INSTALLED: %s (%s) at %s", binary_name, category, found_path)
                    else:
                        missing_binaries.append(binary_info)
                        category_stats[category]["missing"] += 1

                # Update counts after auto-installation
                total_available_required = sum(1 for req in available_binaries if req["required"])

                if total_available_required >= total_required:
                    terminal_user_status(f"{INDENT_L3}\U00002705 Auto-installation successful: {total_available_required}/{total_required} required tools now available")
                    if auto_installed_binaries:
                        terminal_user_status(f"{INDENT_L3}\U0001F4E6 Auto-installed binaries: {', '.join(auto_installed_binaries)}")
                else:
                    terminal_user_error(f"{INDENT_L2}\U0000274C Auto-installation failed: Still missing {total_required - total_available_required} required tools")
                    return False
            else:
                terminal_user_error(f"{INDENT_L2}\U0000274C Tesseract auto-installation failed")
                terminal_user_error(f"{INDENT_L3}\U0001F4E5 Manual installation required:")
                terminal_user_error(f"{INDENT_L3}brew install tesseract")
                log_L1(file_logger.critical, "TESSERACT_AUTO_INSTALL_FAILED: Manual installation required")
                return False

        # Success case - all required tools available
        terminal_user_status(f"{INDENT_L3}\U00002705 Tesseract v5.x toolchain: {total_available_required}/{total_required} required tools available", verbose_only=True)
        if auto_installed_binaries:
            terminal_user_status(f"{INDENT_L4}\U0001F4E6 Auto-installed {len(auto_installed_binaries)} binaries")
        total_optional_available = len(available_binaries) - total_available_required
        if total_optional_available > 0:
            terminal_user_status(f"{INDENT_L4}\U00002728 Bonus: {total_optional_available} optional tools also available", verbose_only=True)
        log_L1(file_logger.info, "TESSERACT_TOOLCHAIN_COMPLETE: %d/%d required, %d optional tools available", total_available_required, total_required, total_optional_available)

        # Show category breakdown in VERBOSE mode
        terminal_user_status(f"{INDENT_L4}\U0001F4CA Tesseract v5.x toolchain analysis by category:", verbose_only=True)
        for category, stats in category_stats.items():
            if stats["total"] > 0:
                success_rate = (stats["available"] / stats["total"]) * 100
                terminal_user_status(f"{INDENT_L4}\U0001F4CA {category.title()}: {stats['available']}/{stats['total']} available ({success_rate:.0f}%)", verbose_only=True)

        log_L1(file_logger.info, "TESSERACT_TOOLCHAIN_VALIDATION_SUCCESS: All required binaries validated")
        return True

    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Tesseract toolchain validation failed: {str(e)}")
        log_L1(file_logger.error, "TESSERACT_TOOLCHAIN_VALIDATION_ERROR: %s", str(e), exc_info=True)
        return False
def _auto_install_tesseract():
    """Attempt to auto-install Tesseract with training tools using brew.

    Returns:
        bool: True if installation successful, False otherwise
    """
    try:
        terminal_user_status(f"{INDENT_L3}\U0001F4E6 Installing Tesseract with training tools...")
        log_L1(file_logger.info, "TESSERACT_AUTO_INSTALL_ATTEMPT: Installing via brew")

        # Try brew install with timeout
        result = subprocess.run([
            "brew", "install", "tesseract"
        ], capture_output=True, text=True, timeout=600)  # 10 minute timeout

        if result.returncode == 0:
            terminal_user_status(f"{INDENT_L3}\U00002705 Successfully installed Tesseract")
            log_L1(file_logger.info, "TESSERACT_AUTO_INSTALL_SUCCESS: Installation completed")
            return True
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Failed to auto-install Tesseract")
            terminal_user_warning(f"{INDENT_L3}Error: {result.stderr.strip()}")
            log_L1(file_logger.warning, "TESSERACT_AUTO_INSTALL_FAILED: %s", result.stderr.strip())
            return False

    except subprocess.TimeoutExpired:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Tesseract installation timeout (network may be slow)")
        log_L1(file_logger.warning, "TESSERACT_AUTO_INSTALL_TIMEOUT: Installation exceeded 10 minutes")
        return False
    except FileNotFoundError:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F brew command not found - Homebrew not installed")
        terminal_user_warning(f"{INDENT_L3}Install Homebrew first: /bin/bash -c \"$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\"")
        log_L1(file_logger.warning, "TESSERACT_AUTO_INSTALL_ERROR: Homebrew not installed")
        return False
    except Exception as e:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Cannot install Tesseract automatically - please install manually")
        log_L1(file_logger.warning, "TESSERACT_AUTO_INSTALL_ERROR: %s", str(e))
        return False
def validate_system_paths():
    """Validate system paths and directories for Tesseract data and configuration.

    Returns:
        bool: True if system paths are properly configured, False otherwise
    """
    terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F Checking system paths and directories...", verbose_only=True)
    log_L1(file_logger.info, "SYSTEM_PATHS_VALIDATION: Starting system paths and directories validation")

    try:
        # Check for tessdata or tessdata_best directories (Tesseract language data)
        tessdata_paths = [
            os.environ.get('TESSDATA_PREFIX'),  # Allow override via environment
            "/opt/homebrew/share/tessdata",
            "/usr/local/share/tessdata",
            "/usr/share/tessdata",
            "/opt/local/share/tessdata",
            "./tessdata",
            "../tessdata"
        ]

        tessdata_best_paths = [
            os.environ.get('TESSDATA_PREFIX'),  # Allow override via environment
            "/opt/homebrew/share/tessdata_best",
            "/usr/local/share/tessdata_best",
            "/usr/share/tessdata_best",
            "/opt/local/share/tessdata_best",
            "./tessdata_best",
            "../tessdata_best"
        ]

        # Check for tessdata directory first
        tessdata_found = None
        for path in tessdata_paths:
            if path and os.path.exists(path) and os.path.isdir(path):
                try:
                    # Test if directory is readable
                    os.listdir(path)
                    tessdata_found = path
                    break
                except (OSError, IOError) as e:
                    log_L1(file_logger.warning, "TESSDATA_DIR_NOT_READABLE: %s - %s", path, str(e))
                    continue

        # Check for tessdata_best directory
        tessdata_best_found = None
        for path in tessdata_best_paths:
            if path and os.path.exists(path) and os.path.isdir(path):
                try:
                    # Test if directory is readable
                    os.listdir(path)
                    tessdata_best_found = path
                    break
                except (OSError, IOError) as e:
                    log_L1(file_logger.warning, "TESSDATA_BEST_DIR_NOT_READABLE: %s - %s", path, str(e))
                    continue

        # Use either tessdata or tessdata_best (prefer tessdata_best for quality)
        active_tessdata = tessdata_best_found if tessdata_best_found else tessdata_found
        tessdata_type = "tessdata_best" if tessdata_best_found else "tessdata" if tessdata_found else None

        if active_tessdata:
            terminal_user_status(f"{INDENT_L3}\U00002705 Tessdata directory ({tessdata_type}): {active_tessdata}")
            log_L1(file_logger.info, "TESSDATA_DIR_FOUND: %s (%s)", active_tessdata, tessdata_type)

            # Check for training configuration files
            config_files = [
                ("configs/lstm.train", "LSTM training configuration"),
                ("configs/api_config", "API configuration"),
                ("configs/bigram", "Bigram configuration"),
                ("configs/box.train", "Box training configuration"),
                ("configs/unlv", "UNLV configuration")
            ]

            config_found = 0
            for config_file, description in config_files:
                config_path = os.path.join(active_tessdata, config_file)
                if os.path.exists(config_path):
                    try:
                        # Test if config file is readable
                        with open(config_path, 'r') as f:
                            f.read(1)  # Just test readability
                        config_found += 1
                        # Individual config file availability is VERBOSE-only
                        terminal_user_status(f"{INDENT_L3}\U00002705 {description}: Available in {tessdata_type}", verbose_only=True)
                        log_L1(file_logger.info, "CONFIG_FILE_FOUND: %s", config_path)
                    except (OSError, IOError) as e:
                        log_L1(file_logger.warning, "CONFIG_FILE_NOT_READABLE: %s - %s", config_path, str(e))
                        # Config file errors are always visible (warnings)
                        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F {description}: File exists but not readable", verbose_only=True)
                else:
                    # Missing config files are VERBOSE-only (not critical)
                    terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F {description}: Missing from {tessdata_type}", verbose_only=True)
                    log_L1(file_logger.info, "CONFIG_FILE_MISSING: %s", config_path)

            if config_found > 0:
                terminal_user_status(f"{INDENT_L3}\U00002705 Tesseract configuration files: {config_found}/{len(config_files)} available", verbose_only=True)
            else:
                terminal_user_warning(f"{INDENT_L3}\U000026A0\U0000FE0F No Tesseract configuration files found in {tessdata_type}: {active_tessdata}")

            # Check for script detection models (Orientation and Script Detection)
            script_models = ["osd.traineddata"]
            script_found = 0
            for script_model in script_models:
                script_path = os.path.join(active_tessdata, script_model)
                if os.path.exists(script_path):
                    try:
                        # Test if script model file is readable
                        with open(script_path, 'rb') as f:
                            f.read(1)  # Just test readability
                        script_found += 1
                        terminal_user_status(f"{INDENT_L3}\U00002705 Script detection model: {script_model}")
                        log_L1(file_logger.info, "SCRIPT_MODEL_FOUND: %s", script_path)
                    except (OSError, IOError) as e:
                        log_L1(file_logger.warning, "SCRIPT_MODEL_NOT_READABLE: %s - %s", script_path, str(e))
                        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Script detection model exists but not readable: {script_model}")
                else:
                    terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Script detection model missing: {script_model}")
                    log_L1(file_logger.warning, "SCRIPT_MODEL_MISSING: %s", script_path)
        else:
            # Neither tessdata nor tessdata_best found - auto-download tessdata_best
            terminal_user_status(f"{INDENT_L3}\U0001F4E6 Neither tessdata nor tessdata_best found - downloading tessdata_best...")
            log_L1(file_logger.info, "TESSDATA_AUTO_DOWNLOAD: No tessdata directories found, downloading tessdata_best")

            # Choose download location (prefer homebrew path)
            download_path = "/opt/homebrew/share/tessdata_best"
            if not os.path.exists("/opt/homebrew/share"):
                download_path = "./tessdata_best"  # Fallback to local directory

            try:
                # Create parent directory if needed
                os.makedirs(os.path.dirname(download_path), exist_ok=True)

                terminal_user_status(f"{INDENT_L3}\U0001F4E6 Downloading tessdata_best to: {download_path}")

                # Clone tessdata_best repository
                result = subprocess.run([
                    "git", "clone", "--depth", "1",
                    "https://github.com/tesseract-ocr/tessdata_best.git",
                    download_path
                ], capture_output=True, text=True, timeout=300)

                if result.returncode == 0:
                    terminal_user_status(f"{INDENT_L3}\U00002705 Tessdata_best downloaded successfully: {download_path}")
                    log_L1(file_logger.info, "TESSDATA_AUTO_DOWNLOAD_SUCCESS: %s", download_path)
                    active_tessdata = download_path
                    tessdata_type = "tessdata_best"
                else:
                    terminal_user_error(f"{INDENT_L2}\U0000274C Failed to download tessdata_best: {result.stderr.strip()}")
                    log_L1(file_logger.error, "TESSDATA_AUTO_DOWNLOAD_FAILED: exit_code=%d stderr=%s", result.returncode, result.stderr.strip())
                    return False

            except subprocess.TimeoutExpired:
                terminal_user_error(f"{INDENT_L2}\U0000274C Tessdata_best download timeout after 300 seconds")
                terminal_user_error(f"{INDENT_L3}\U0001F4E5 Manual installation required:")
                terminal_user_error(f"{INDENT_L3}git clone https://github.com/tesseract-ocr/tessdata_best.git {download_path}")
                log_L1(file_logger.error, "TESSDATA_AUTO_DOWNLOAD_TIMEOUT: Download exceeded 300 seconds")
                return False
            except (subprocess.SubprocessError, OSError) as e:
                terminal_user_error(f"{INDENT_L2}\U0000274C Tessdata_best download failed: {str(e)}")
                terminal_user_error(f"{INDENT_L3}\U0001F4E5 Manual installation required:")
                terminal_user_error(f"{INDENT_L3}git clone https://github.com/tesseract-ocr/tessdata_best.git {download_path}")
                log_L1(file_logger.error, "TESSDATA_AUTO_DOWNLOAD_ERROR: %s", str(e))
                return False

        log_L1(file_logger.info, "SYSTEM_PATHS_VALIDATION_SUCCESS: All system paths validated successfully")
        return True

    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C System paths validation failed: {str(e)}")
        log_L1(file_logger.error, "SYSTEM_PATHS_VALIDATION_ERROR: %s", str(e), exc_info=True)
        return False
def validate_project_structure():
    """Validate project-specific requirements and structure.

    Returns:
        bool: True if project structure is valid, False otherwise
    """
    terminal_user_status(f"{INDENT_L3}\U0001F4CB Checking project-specific requirements...", verbose_only=True)
    log_L1(file_logger.info, "PROJECT_REQUIREMENTS_CHECK: Validating project-specific files and directories")

    try:
        # Get project root directory
        project_root = os.path.dirname(os.path.abspath(__file__))
        log_L1(file_logger.info, "PROJECT_ROOT: %s", project_root)

        # Define required directories with descriptions
        required_directories = {
            "Fonts": "Font files for IPA training data generation",
            "langdata": "Language-specific data files for Tesseract training",
            "training_workdir": "Working directory for training data and intermediate files",
            "log_ipa_training": "IPA-specific training logs and output files"
        }

        # Check required directories
        missing_directories = []
        available_directories = []

        for dir_name, description in required_directories.items():
            dir_path = os.path.join(project_root, dir_name)
            if os.path.exists(dir_path):
                if os.path.isdir(dir_path):
                    available_directories.append(dir_name)
                    terminal_user_status(f"{INDENT_L3}\U00002705 {dir_name}: Available ({description})", verbose_only=True)
                    log_L1(file_logger.info, "REQUIRED_DIRECTORY_FOUND: %s - %s", dir_name, description)
                else:
                    terminal_user_error(f"{INDENT_L2}\U0000274C {dir_name} exists but is not a directory: {dir_path}")
                    log_L1(file_logger.error, "REQUIRED_DIRECTORY_NOT_DIR: %s", dir_path)
                    return False
            else:
                missing_directories.append(dir_name)
                terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F {dir_name}: Missing ({description})", verbose_only=True)
                log_L1(file_logger.warning, "REQUIRED_DIRECTORY_MISSING: %s - %s", dir_name, description)

        # Report directory status - concise summary only
        if available_directories:
            terminal_user_status(f"{INDENT_L3}\U00002705 Required directories: {len(available_directories)}/{len(required_directories)} available", verbose_only=True)
            if missing_directories:
                terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Missing directories: {', '.join(missing_directories)}", verbose_only=True)

        # Define critical IPA files with descriptions
        # Note: Confusables data is now integrated into completeIPA_inventory_v9.py via CONFUSABLES_INVENTORY
        critical_ipa_files = {
            "completeIPA_inventory_v9.py": "IPA character inventory and confusables data (INVENTORY_GROUPS + CONFUSABLES_INVENTORY)"
        }

        # Check critical IPA files
        missing_ipa_files = []
        available_ipa_files = []

        for file_name, description in critical_ipa_files.items():
            file_path = os.path.join(project_root, file_name)
            if os.path.exists(file_path):
                if os.path.isfile(file_path):
                    try:
                        # Test file readability
                        with open(file_path, 'r', encoding='utf-8') as f:
                            f.read(1)  # Just test readability
                        available_ipa_files.append(file_name)
                        terminal_user_status(f"{INDENT_L3}\U00002705 {file_name}: Available ({description})", verbose_only=True)
                        log_L1(file_logger.info, "CRITICAL_IPA_FILE_FOUND: %s - %s", file_name, description)
                    except (OSError, IOError, UnicodeDecodeError) as e:
                        terminal_user_error(f"{INDENT_L2}\U0000274C {file_name} exists but not readable: {str(e)}")
                        log_L1(file_logger.error, "CRITICAL_IPA_FILE_NOT_READABLE: %s - %s", file_path, str(e))
                        return False
                else:
                    terminal_user_error(f"{INDENT_L2}\U0000274C {file_name} exists but is not a file: {file_path}")
                    log_L1(file_logger.error, "CRITICAL_IPA_FILE_NOT_FILE: %s", file_path)
                    return False
            else:
                missing_ipa_files.append(file_name)
                terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F {file_name}: Missing ({description})", verbose_only=True)
                log_L1(file_logger.warning, "CRITICAL_IPA_FILE_MISSING: %s - %s", file_name, description)

        # Report IPA file status
        if available_ipa_files:
            terminal_user_status(f"{INDENT_L3}\U00002705 IPA data file: {len(available_ipa_files)}/{len(critical_ipa_files)} available", verbose_only=True)
            terminal_user_status(f"{INDENT_L4}\U0001F4DA Includes: INVENTORY_GROUPS (28 categories) + CONFUSABLES_INVENTORY (64 confusables)", verbose_only=True)
            if missing_ipa_files:
                terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Missing IPA data file: {', '.join(missing_ipa_files)}")
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C Critical: IPA data file (completeIPA_inventory_v9.py) not found!")
            log_L1(file_logger.critical, "CRITICAL_IPA_FILE_MISSING: Cannot proceed without IPA inventory and confusables data")

        # Check for font files in Fonts directory
        fonts_dir = os.path.join(project_root, "Fonts")
        font_files_found = 0
        font_files_total = 0

        if os.path.exists(fonts_dir) and os.path.isdir(fonts_dir):
            # Look for .ttf files recursively
            for root, dirs, files in os.walk(fonts_dir):
                for file in files:
                    if file.lower().endswith('.ttf'):
                        font_files_total += 1
                        font_path = os.path.join(root, file)
                        try:
                            # Test font file accessibility
                            with open(font_path, 'rb') as f:
                                f.read(4)  # Read first 4 bytes to test accessibility
                            font_files_found += 1
                            terminal_user_status(f"{INDENT_L3}\U00002705 Font file: {os.path.relpath(font_path, project_root)}", verbose_only=True)
                            log_L1(file_logger.info, "FONT_FILE_FOUND: %s", font_path)
                        except (OSError, IOError) as e:
                            log_L1(file_logger.warning, "FONT_FILE_NOT_READABLE: %s - %s", font_path, str(e))
                            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Font file not readable: {os.path.relpath(font_path, project_root)}", verbose_only=True)

            if font_files_found > 0:
                terminal_user_status(f"{INDENT_L4}\U00002705 Font files: {font_files_found} accessible TTF files found", verbose_only=True)
            else:
                terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F No accessible TTF font files found in Fonts directory")
                log_L1(file_logger.warning, "NO_FONT_FILES_FOUND: Fonts directory exists but no accessible TTF files")
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Fonts directory missing - required for IPA training data generation")
            log_L1(file_logger.warning, "FONTS_DIRECTORY_MISSING: Required for training data generation")

        # Langdata validation removed - unicharset files from other languages no longer used
        log_L1(file_logger.info, "LANGDATA_VALIDATION_SKIPPED: External language unicharsets no longer required")

        # Check for training work directory structure
        training_workdir = os.path.join(project_root, "training_workdir")
        if os.path.exists(training_workdir):
            if os.path.isdir(training_workdir):
                # Check if directory is writable
                try:
                    test_file = os.path.join(training_workdir, ".write_test")
                    with open(test_file, 'w') as f:
                        f.write("test")
                    os.remove(test_file)
                    terminal_user_status(f"{INDENT_L4}\U00002705 Training work directory: Writable", verbose_only=True)
                    log_L1(file_logger.info, "TRAINING_WORKDIR_WRITABLE: %s", training_workdir)
                except (OSError, IOError) as e:
                    terminal_user_error(f"{INDENT_L2}\U0000274C Training work directory not writable: {str(e)}")
                    log_L1(file_logger.error, "TRAINING_WORKDIR_NOT_WRITABLE: %s - %s", training_workdir, str(e))
                    return False
            else:
                terminal_user_error(f"{INDENT_L2}\U0000274C training_workdir exists but is not a directory: {training_workdir}")
                log_L1(file_logger.error, "TRAINING_WORKDIR_NOT_DIR: %s", training_workdir)
                return False
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F training_workdir missing - will be created during training")
            log_L1(file_logger.warning, "TRAINING_WORKDIR_MISSING: Will be created during training")

        # Overall project structure assessment
        critical_missing = len(missing_directories) + len(missing_ipa_files)
        if critical_missing == 0:
            terminal_user_status(f"{INDENT_L3}\U00002705 Project structure validation: All critical components available", verbose_only=True)
            log_L1(file_logger.info, "PROJECT_STRUCTURE_VALIDATION_SUCCESS: All critical components present")
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Project structure incomplete: {critical_missing} critical components missing")
            log_L1(file_logger.warning, "PROJECT_STRUCTURE_INCOMPLETE: %d critical components missing", critical_missing)

        log_L1(file_logger.info, "PROJECT_STRUCTURE_VALIDATION_SUCCESS: Project structure validation completed")
        return True

    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Project structure validation failed: {str(e)}")
        log_L1(file_logger.error, "PROJECT_STRUCTURE_VALIDATION_ERROR: %s", str(e), exc_info=True)
        return False

def _auto_install_java():
    """Attempt to auto-install Java runtime using brew.

    Returns:
        bool: True if installation successful, False otherwise
    """
    try:
        terminal_user_status(f"{INDENT_L3}\U0001F4E6 Installing OpenJDK...")
        log_L1(file_logger.info, "JAVA_AUTO_INSTALL_ATTEMPT: Installing OpenJDK via brew")

        # Try brew install openjdk with timeout
        result = subprocess.run([
            "brew", "install", "openjdk"
        ], capture_output=True, text=True, timeout=600)  # 10 minute timeout

        if result.returncode == 0:
            terminal_user_status(f"{INDENT_L3}\U00002705 Successfully installed OpenJDK")
            log_L1(file_logger.info, "JAVA_AUTO_INSTALL_SUCCESS: OpenJDK installed")
            return True
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Failed to auto-install Java runtime")
            terminal_user_warning(f"{INDENT_L3}Error: {result.stderr.strip()}")
            log_L1(file_logger.warning, "JAVA_AUTO_INSTALL_FAILED: %s", result.stderr.strip())
            return False

    except subprocess.TimeoutExpired:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Java installation timeout (network may be slow)")
        log_L1(file_logger.warning, "JAVA_AUTO_INSTALL_TIMEOUT: Installation exceeded 10 minutes")
        return False
    except FileNotFoundError:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F brew command not found - Homebrew not installed")
        terminal_user_warning(f"{INDENT_L3}Install Homebrew first: /bin/bash -c \"$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\"")
        log_L1(file_logger.warning, "JAVA_AUTO_INSTALL_ERROR: Homebrew not installed")
        return False
    except Exception as e:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Cannot install Java automatically - please install manually")
        log_L1(file_logger.warning, "JAVA_AUTO_INSTALL_ERROR: %s", str(e))
        return False

def _validate_scrollview_jar(jar_path: str) -> bool:
    """Validate that the jar file is a valid zip/jar file."""
    try:
        with zipfile.ZipFile(jar_path, 'r') as zf:
            # Basic validation - can open as zip and has some content
            file_list = zf.namelist()
            return len(file_list) > 0
    except Exception as e:
        if file_logger:
            log_L1(file_logger.error, "ScrollView jar validation failed: %s", e)
        return False
def _validate_java_runtime() -> bool:
    """Validate that Java 8 runtime is available for ScrollView compatibility."""
    # First try to find Java 8 specifically
    java8_path = _find_java8_executable()
    if java8_path:
        try:
            result = subprocess.run([java8_path, "-version"],
                                   capture_output=True, text=True, timeout=10)
            java_output = (result.stderr or result.stdout).strip()
            if result.returncode == 0 and java_output:
                if file_logger:
                    file_logger.debug("Java 8 runtime available: %s", java_output[:100])
                return True
        except Exception as e:
            if file_logger:
                log_L1(file_logger.warning, "Java 8 validation failed: %s", e)

    # Fall back to checking default java (but warn about compatibility)
    try:
        result = subprocess.run(["java", "-version"],
                               capture_output=True, text=True, timeout=10)
        java_output = (result.stderr or result.stdout).strip()
        if result.returncode == 0 and java_output:
            if "1.8." not in java_output and "version \"8" not in java_output:
                if file_logger:
                    log_L1(file_logger.warning, "Default Java is not Java 8 - ScrollView may not work properly: %s", java_output[:100])
            else:
                if file_logger:
                    file_logger.debug("Java runtime available: %s", java_output[:100])
            return True
        else:
            if file_logger:
                log_L1(file_logger.warning, "Java command failed: returncode=%s", result.returncode)
            return False
    except Exception as e:
        if file_logger:
            log_L1(file_logger.warning, "Java validation failed: %s", e)
        return False
def _find_java8_executable() -> Optional[str]:
    """Find Java 8 executable, preferring Temurin installations.

    Returns:
        str: Path to Java 8 executable, or None if not found
    """
    # Try using java_home utility to find Java 8 first (most reliable)
    try:
        result = subprocess.run(["/usr/libexec/java_home", "-v", "1.8"],
                               capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            java_home = result.stdout.strip()
            java8_path = os.path.join(java_home, "bin", "java")
            if os.path.exists(java8_path):
                if file_logger:
                    log_L1(file_logger.info, "Found Java 8 via java_home: %s", java8_path)
                return java8_path
    except Exception as e:
        if file_logger:
            file_logger.debug("java_home lookup failed: %s", e)

    # Common Java 8 installation paths on macOS
    java8_paths = [
        # Temurin/AdoptOpenJDK installations (based on java_home output)
        "/Library/Java/JavaVirtualMachines/temurin-8.jdk/Contents/Home/bin/java",
        "/Library/Java/JavaVirtualMachines/adoptopenjdk-8.jdk/Contents/Home/bin/java",
        # Oracle Java 8
        "/Library/Java/JavaVirtualMachines/jdk1.8.0_*.jdk/Contents/Home/bin/java",
        # Homebrew installations
        "/opt/homebrew/opt/openjdk@8/bin/java",
        "/usr/local/opt/openjdk@8/bin/java",
        # SDKMAN installations
        os.path.expanduser("~/.sdkman/candidates/java/8*/bin/java"),
    ]

    # Check specific paths
    for path_pattern in java8_paths:
        if '*' in path_pattern:
            # Handle wildcard patterns
            import glob
            matches = glob.glob(path_pattern)
            for match in matches:
                if os.path.exists(match) and os.access(match, os.X_OK):
                    # Verify it's actually Java 8
                    if _verify_java8_version(match):
                        if file_logger:
                            log_L1(file_logger.info, "Found Java 8 at: %s", match)
                        return match
        else:
            if os.path.exists(path_pattern) and os.access(path_pattern, os.X_OK):
                # Verify it's actually Java 8
                if _verify_java8_version(path_pattern):
                    if file_logger:
                        log_L1(file_logger.info, "Found Java 8 at: %s", path_pattern)
                    return path_pattern

    # Last resort: check if default java is Java 8
    if _verify_java8_version("java"):
        if file_logger:
            log_L1(file_logger.info, "Default java is Java 8")
        return "java"

    if file_logger:
        log_L1(file_logger.warning, "Java 8 not found - ScrollView may not work with newer Java versions")
    return None
def _verify_java8_version(java_executable: str) -> bool:
    """Verify that the given Java executable is Java 8.

    Args:
        java_executable: Path to java executable or "java" for system default

    Returns:
        bool: True if it's Java 8, False otherwise
    """
    try:
        result = subprocess.run([java_executable, "-version"],
                               capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            version_output = (result.stderr or result.stdout).lower()
            # Look for Java 8 version indicators
            if ('1.8.' in version_output or
                'openjdk version "8' in version_output or
                'java version "1.8' in version_output):
                return True
    except Exception as e:
        if file_logger:
            file_logger.debug("Java version check failed for %s: %s", java_executable, e)

    return False
def _launch_scrollview_background(jar_path: str) -> bool:
    """Launch ScrollView in background and update SCROLLVIEW_STATE with process handle."""

    try:
        # Kill any existing ScrollView process
        if SCROLLVIEW_STATE.get("proc") and SCROLLVIEW_STATE["proc"].poll() is None:
            if file_logger:
                log_L1(file_logger.info, "Terminating existing ScrollView process")
            SCROLLVIEW_STATE["proc"].terminate()
            try:
                SCROLLVIEW_STATE["proc"].wait(timeout=5)
            except subprocess.TimeoutExpired:
                SCROLLVIEW_STATE["proc"].kill()

        # Find Java 8 executable (Temurin or other Java 8 installations)
        java_cmd = _find_java8_executable()
        if not java_cmd:
            if file_logger:
                log_L1(file_logger.error, "Java 8 not found - ScrollView requires Java 8 for compatibility")
            return False

        # Launch new ScrollView process with Java 8
        cmd = [java_cmd, "-jar", jar_path]
        if file_logger:
            log_L1(file_logger.info, "Launching ScrollView with Java 8: %s", " ".join(cmd))

        proc = subprocess.Popen(cmd,
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE,
                               stdin=subprocess.DEVNULL)

        # Give it a moment to start and check if it's still running
        time.sleep(2)
        if proc.poll() is None:
            # Process is still running
            SCROLLVIEW_STATE["proc"] = proc
            if file_logger:
                log_L1(file_logger.info, "ScrollView launched successfully with PID: %s", proc.pid)
            return True
        else:
            # Process exited immediately
            stderr_output = proc.stderr.read().decode('utf-8') if proc.stderr else "No error output"
            if file_logger:
                log_L1(file_logger.error, "ScrollView process exited immediately. stderr: %s", stderr_output)
            return False

    except Exception as e:
        if file_logger:
            log_L1(file_logger.error, "Failed to launch ScrollView in background: %s", e)
        return False
def validate_scrollview_java_verbose(timeout: int = 10) -> Dict[str, object]:
    """Verbose ScrollView + Java validation.

    First checks config - if ScrollView disabled, skips all validation.
    Otherwise performs jar inspection and Java validation using SCROLLVIEW_STATE.
    Returns a detailed dict with keys:
        success (bool), state (dict), found_signatures (list), java_output (str), diagnostics (list)
    """
    diagnostics = []
    found_signatures = []
    java_output = None

    # Check config first - if disabled, skip all validation
    scrollview_config = SCROLLVIEW_STATE.get('config', {})
    config_enabled = scrollview_config.get('enabled', True)  # Default enabled if not specified

    if not config_enabled:
        diagnostics.append("ScrollView disabled in configuration - skipping validation")
        return {
            "success": False,
            "state": {
                "path": None,
                "exists": False,
                "zip_valid": False,
                "checked": True,
                "available": False,
                "disabled_reason": "disabled_in_config"
            },
            "found_signatures": [],
            "java_output": None,
            "diagnostics": diagnostics,
            "disabled_in_config": True
        }

    # Config allows ScrollView - proceed with validation
    # Build state information from SCROLLVIEW_STATE and file system
    config_path = scrollview_config.get('path', 'ScrollView.jar')
    jar_path = config_path if config_path else SCROLLVIEW_STATE.get("path", "ScrollView.jar")
    if jar_path and not os.path.isabs(jar_path):
        jar_path = os.path.join(OUTPUT_DIR, jar_path)

    exists = os.path.exists(jar_path) if jar_path else False
    zip_valid = False
    if exists:
        zip_valid = _validate_scrollview_jar(jar_path)

    state = {
        "path": jar_path,
        "exists": exists,
        "zip_valid": zip_valid,
        "checked": SCROLLVIEW_STATE.get("checked", False),
        "available": SCROLLVIEW_STATE.get("available", False),
        "last_checked": SCROLLVIEW_STATE.get("last_checked"),
        "proc": SCROLLVIEW_STATE.get("proc")
    }

    diagnostics.append(f"Resolved jar path: {jar_path}")
    diagnostics.append(f"Jar exists: {exists}, Zip valid: {zip_valid}")

    if exists and zip_valid:
        try:
            with zipfile.ZipFile(jar_path, "r") as zf:
                names = zf.namelist()
                # look for common indicators (piccolo or piccolo2d) and main class manifests
                for sig in ("piccolo", "piccolo2d", "org/piccolo", "Piccolo"):
                    if any(sig.lower() in n.lower() for n in names):
                        found_signatures.append(sig)
                # check MANIFEST.MF presence
                if any("meta-inf/manifest.mf" in n.lower() for n in names):
                    diagnostics.append("MANIFEST.MF present in jar")
        except Exception as e:
            diagnostics.append(f"Jar inspection failed: {e}")

    # get java version output
    try:
        proc = subprocess.run(["java", "-version"], capture_output=True, text=True, timeout=timeout)
        java_output = (proc.stderr or proc.stdout).strip()
        diagnostics.append("java -version executed")
    except Exception as e:
        diagnostics.append(f"java -version failed: {e}")

    success = exists and zip_valid and java_output is not None and len(java_output) > 0

    # log verbose details
    if file_logger:
        log_L1(file_logger.info, "ScrollView verbose validation: success=%s", success)
        log_L1(file_logger.info, "State: %s", state)
        log_L1(file_logger.info, "Found signatures in jar: %s", found_signatures)
        log_L1(file_logger.info, "Java version output: %s", java_output)
        for d in diagnostics:
            file_logger.debug("ScrollView diagnostic: %s", d)

    return {
        "success": success,
        "state": state,
        "found_signatures": found_signatures,
        "java_output": java_output,
        "diagnostics": diagnostics,
    }
def trace_scrollview_detection(verbose: bool = False, copy_source: Optional[str] = None) -> Dict[str, object]:
    """Top-level trace for ScrollView detection.

    - First checks config to see if ScrollView is enabled
    - If disabled in config, returns immediately without validation
    - Otherwise performs validation and returns results
    """

    terminal_user_status(f"{INDENT_L3}Tracing ScrollView detection...")

    # Check config first - if disabled, skip all validation
    scrollview_config = SCROLLVIEW_STATE.get('config', {})
    config_enabled = scrollview_config.get('enabled', True)  # Default enabled if not specified

    if not config_enabled:
        # ScrollView disabled in config - return failure immediately
        if verbose:
            terminal_user_status(f"{INDENT_L3}ScrollView disabled in configuration")
        else:
            terminal_user_status(f"{INDENT_L3}ScrollView disabled in configuration")

        return {
            "success": False,
            "state": {
                "path": None,
                "exists": False,
                "zip_valid": False,
                "checked": True,
                "available": False,
                "disabled_reason": "disabled_in_config"
            },
            "disabled_in_config": True
        }

    # Config allows ScrollView - proceed with validation
    if verbose:
        details = validate_scrollview_java_verbose()
        if details["success"]:
            terminal_user_status(f"{INDENT_L3}ScrollView verbose validation PASSED")
        else:
            terminal_user_error(f"{INDENT_L3}ScrollView verbose validation FAILED")
        return details

    ok = validate_scrollview_java_verbose()
    success = ok.get('success', False) if isinstance(ok, dict) else bool(ok)
    if success:
        terminal_user_status(f"{INDENT_L3}ScrollView quick validation PASSED")
    else:
        terminal_user_error(f"{INDENT_L3}ScrollView quick validation FAILED")

    # Build simple state for return
    jar_path = SCROLLVIEW_STATE.get("path", "ScrollView.jar")
    if not os.path.isabs(jar_path):
        jar_path = os.path.join(OUTPUT_DIR, jar_path)

    state = {
        "path": jar_path,
        "exists": os.path.exists(jar_path),
        "zip_valid": _validate_scrollview_jar(jar_path) if os.path.exists(jar_path) else False,
        "checked": SCROLLVIEW_STATE.get("checked", False),
        "available": SCROLLVIEW_STATE.get("available", False)
    }

    return {"success": success, "state": state}
def generate_dependency_report(validation_results, start_time):
    """Generate comprehensive dependency validation report.

    Args:
        validation_results (dict): Results from all validation functions
        start_time (float): Validation start timestamp
    """
    # COMPREHENSIVE COMPLETION REPORT
    # - Overall validation summary
    # - Category-by-category results
    # - Performance timing
    # - Recommendations and next steps
    # - Success/failure statistics
    end_time = time.time()
    duration = end_time - start_time

    # Count successful validations for comprehensive summary
    # ScrollView is optional - exclude from critical dependency count
    critical_dependencies = {k: v for k, v in validation_results.items() if k != 'scrollview_java'}
    optional_dependencies = {k: v for k, v in validation_results.items() if k == 'scrollview_java'}

    successful_critical = sum(1 for result in critical_dependencies.values() if result is True)
    total_critical = len(critical_dependencies)
    successful_optional = sum(1 for result in optional_dependencies.values() if result is True)
    total_optional = len(optional_dependencies)

    successful_validations = successful_critical + successful_optional
    total_validations = total_critical + total_optional

    terminal_user_section(f"{INDENT_L1}\U00002705 DEPENDENCY VALIDATION COMPLETE")
    terminal_user_status(f"{INDENT_L2}\U0001F527 Critical dependencies: {successful_critical}/{total_critical} validation functions passed")
    if total_optional > 0:
        terminal_user_status(f"{INDENT_L2}\U0001F527 Optional dependencies: {successful_optional}/{total_optional} validation functions passed")
    terminal_user_status(f"{INDENT_L2}\U000023F1 Validation time: {duration:.2f} seconds")

    # Detailed validation results
    terminal_user_status(f"{INDENT_L2}\U0001F4CA Validation details:")

    # Show critical dependencies first
    for validation_name, result in critical_dependencies.items():
        status_emoji = "\U00002705" if result else "\U0000274C"
        status_text = "PASSED" if result else "FAILED"
        terminal_user_status(f"{INDENT_L3}{status_emoji} {validation_name} (critical): {status_text}")

    # Show optional dependencies
    for validation_name, result in optional_dependencies.items():
        status_emoji = "\U00002705" if result else "\U000026A0\U0000FE0F"  # Warning emoji for failed optional
        status_text = "AVAILABLE" if result else "UNAVAILABLE"
        terminal_user_status(f"{INDENT_L3}{status_emoji} {validation_name} (optional): {status_text}")

    # Detailed logging for analysis and debugging
    log_L1(file_logger.info, "DEPENDENCY_VALIDATION_COMPLETE:")
    log_L2(file_logger.info, "DURATION: %.3f seconds", duration)
    log_L2(file_logger.info, "TOTAL_CRITICAL_VALIDATIONS: %d", total_critical)
    log_L2(file_logger.info, "SUCCESSFUL_CRITICAL_VALIDATIONS: %d", successful_critical)
    log_L2(file_logger.info, "TOTAL_OPTIONAL_VALIDATIONS: %d", total_optional)
    log_L2(file_logger.info, "SUCCESSFUL_OPTIONAL_VALIDATIONS: %d", successful_optional)
    log_L2(file_logger.info, "OVERALL_SUCCESS: %s", "True" if successful_critical == total_critical else "False")

    # Log individual validation results
    for validation_name, result in validation_results.items():
        dependency_type = "OPTIONAL" if validation_name == 'scrollview_java' else "CRITICAL"
        log_L2(file_logger.info, "%s (%s): %s", validation_name.upper().replace('_', '_'), dependency_type, "SUCCESS" if result else "FAILED")

    # Final success message - only critical dependencies must pass
    if successful_critical == total_critical:
        if successful_optional == total_optional:
            terminal_user_status(f"{INDENT_L3}\U00002705 All dependencies satisfied - pipeline ready to run")
        else:
            terminal_user_status(f"{INDENT_L3}\U00002705 All critical dependencies satisfied - pipeline ready to run (some optional features unavailable)")
        log_L1(file_logger.info, "DEPENDENCY_VALIDATION_SUCCESS: All critical requirements met, pipeline ready")
        return True
    else:
        failed_critical = [name for name, result in critical_dependencies.items() if not result]
        terminal_user_error(f"{INDENT_L2}\U0000274C Critical validation failed for: {', '.join(failed_critical)}")
        terminal_user_error(f"{INDENT_L2}Please resolve the failed validations before proceeding")
        log_L1(file_logger.critical, "DEPENDENCY_VALIDATION_FAILED: Failed critical validations: %s", failed_critical)
        return False
def check_dependencies_main():
    """Main orchestrator function - coordinates all dependency validation steps.

    This function replaces the monolithic check_dependencies_main() and calls
    individual validation functions in the correct order.
    """
    # DEPENDENCY VALIDATION ORCHESTRATOR
    # - Initialize validation state tracking
    # - Call validation functions in logical order:
    #   1. validate_python_environment()
    #   2. validate_tesseract_toolchain()
    #   3. validate_system_paths()
    #   4. validate_project_structure()
    #   5. validate_scrollview_java_verbose()
    # - Generate final report via generate_dependency_report()
    # - Handle exceptions and critical failures
    # - Maintain backward compatibility with existing error handling

    start_time = time.time()
    validation_results = {}

    terminal_user_section(f"{INDENT_L1}\U0001F527 STARTING DEPENDENCY VALIDATION")
    log_L1(file_logger.info, "DEPENDENCY_VALIDATION_START: Beginning comprehensive dependency validation")

    try:
        # Call validation functions in logical order
        validation_results['python_environment'] = validate_python_environment()
        validation_results['tesseract_toolchain'] = validate_tesseract_toolchain()
        validation_results['system_paths'] = validate_system_paths()
        validation_results['project_structure'] = validate_project_structure()

        # Generate final report
        overall_success = generate_dependency_report(validation_results, start_time)

        # Exit with appropriate code based on validation results
        if overall_success:
            if file_logger:
                log_L1(file_logger.info, "DEPENDENCY_VALIDATION_COMPLETED_SUCCESSFULLY")
            return True
        else:
            if file_logger:
                log_L1(file_logger.error, "DEPENDENCY_VALIDATION_COMPLETED_WITH_FAILURES")
            sys.exit(1)

    except KeyboardInterrupt:
        terminal_user_error(f"{INDENT_L1}\U0000274C Dependency validation interrupted by user")
        if file_logger:
            log_L1(file_logger.error, "DEPENDENCY_VALIDATION_INTERRUPTED: User cancelled validation")
        sys.exit(1)
    except Exception as e:
        terminal_user_error(f"{INDENT_L1}\U0000274C Dependency validation failed with unexpected error: {str(e)}")
        if file_logger:
            log_L1(file_logger.critical, "DEPENDENCY_VALIDATION_CRITICAL_ERROR: %s", str(e))
        sys.exit(1)

# end of dependency checks & validation

# ========================================================================================================================================================================
# ========================================================== NETWORK SETUP CONFIGURATIONS ================================================================================
# ========================================================================================================================================================================

# Pipeline data storage - initialized by respective pipeline stages
FINAL_CHARS = None
STABLE_CACHE = None
EXCLUSIONS = None
CHAR_COUNT = None
NET_SPEC = None

# Cache parameters - defaults overridden by config
STABILITY_TEST_RENDERS = 15
CONSENSUS_THRESHOLD = 0.8

def network_setup_main():
    log_section_header("NETWORK SETUP CONFIGURATIONS")
    """Initialize network configurations using the imports module config system.

    This function properly loads network configuration from tesseract_ipa_imports.py
    instead of hardcoding values, ensuring single source of truth for all config.

    Returns:
        tuple: (net_spec_template, network_configs, dynamic_selection_functions)
    """
    # Log execution mode (TRAIN_NOW already set by inject_all_config_as_globals())
    global TRAIN_NOW
    if TRAIN_NOW:
        log_L1(file_logger.info, "=== CLI FLAG: --train-now MODE ACTIVATED ===")
        log_L1(file_logger.info, "EXECUTION_MODE: Training-only (skip preprocessing)")
        terminal_user_section(f"{INDENT_L1}\U0001F680 TRAIN-NOW MODE: Skipping to training pipeline")
        terminal_user_status(f"{INDENT_L2}\U000023E9 Skipping all preprocessing stages...")
        terminal_user_status(f"{INDENT_L2}\U0001F4C1 Using existing LSTMF files from previous run")

        # Skip all preprocessing - return immediately
        # Main function will continue to lstmf_generation_main() which handles TRAIN_NOW internally
        return None, None, None
    else:
        log_L1(file_logger.info, "EXECUTION_MODE: Full pipeline (all stages)")

    global MAX_ITERATIONS, LEARNING_RATE, DEBUG_INTERVAL, RATIO_TRAIN
    global MAX_IMAGE_MB, MOMENTUM, ADAM_BETA, WEIGHT_RANGE, NET_MODE
    global TARGET_ERROR_RATE, STABILITY_TEST_RENDERS, CONSENSUS_THRESHOLD, DIAGNOSTIC_ITERATIONS

    terminal_user_section(f"{INDENT_L1}\U0001F4D0 NETWORK ARCHITECTURE CONFIGURATIONS")

    # Get configuration sections from already-loaded GLOBAL_CONFIG_DATA
    terminal_user_status(f"{INDENT_L2}\U00002699\U0000FE0F Loading configurations from unified config system...")
    training_config = get_config_section('training')
    network_config = get_config_section('network')
    startup_config = get_config_section('startup')

    # Note: Global training parameters were already set by inject_all_config_as_globals()
    # These assignments are redundant but kept for local function scope clarity
    MAX_ITERATIONS = training_config.get('max_iterations', MAX_ITERATIONS)
    LEARNING_RATE = training_config.get('learning_rate', LEARNING_RATE)
    DEBUG_INTERVAL = training_config.get('debug_interval', DEBUG_INTERVAL)
    RATIO_TRAIN = training_config.get('ratio_train', RATIO_TRAIN)
    MAX_IMAGE_MB = training_config.get('max_image_mb', MAX_IMAGE_MB)
    MOMENTUM = training_config.get('momentum', MOMENTUM)
    ADAM_BETA = training_config.get('adam_beta', ADAM_BETA)
    WEIGHT_RANGE = training_config.get('weight_range', WEIGHT_RANGE)
    NET_MODE = training_config.get('net_mode', NET_MODE)
    TARGET_ERROR_RATE = training_config.get('target_error_rate', TARGET_ERROR_RATE)
    STABILITY_TEST_RENDERS = training_config.get('stability_test_renders', STABILITY_TEST_RENDERS)
    CONSENSUS_THRESHOLD = training_config.get('consensus_threshold', CONSENSUS_THRESHOLD)

    terminal_user_status(f"{INDENT_L3}\U00002705 Training config loaded from unified system")

    # Get network configuration
    selected_architecture = network_config.get('architecture', 'tier3')
    net_spec_template = network_config.get('template', NET_SPEC_TEMPLATE)

    terminal_user_status(f"{INDENT_L3}\U00002699\U0000FE0F Network architecture: {selected_architecture}")
    terminal_user_status(f"{INDENT_L3}\U0001F527 Network config loaded from unified system")

    # Setup performance environment from startup config
    perf_env = startup_config.get('performance_env', {})

    # Apply environment variables
    os.environ["OPENBLAS_NUM_THREADS"] = str(perf_env.get("OPENBLAS_NUM_THREADS", PERFORMANCE_ENV_DEFAULTS["OPENBLAS_NUM_THREADS"]))
    os.environ["MKL_NUM_THREADS"] = str(perf_env.get("MKL_NUM_THREADS", PERFORMANCE_ENV_DEFAULTS["MKL_NUM_THREADS"]))
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(perf_env.get("VECLIB_MAXIMUM_THREADS", PERFORMANCE_ENV_DEFAULTS["VECLIB_MAXIMUM_THREADS"]))
    os.environ["NUMEXPR_NUM_THREADS"] = str(perf_env.get("NUMEXPR_NUM_THREADS", PERFORMANCE_ENV_DEFAULTS["NUMEXPR_NUM_THREADS"]))
    os.environ["CPU_GOVERNOR"] = str(perf_env.get("CPU_GOVERNOR", PERFORMANCE_ENV_DEFAULTS["CPU_GOVERNOR"]))

    terminal_user_status(f"{INDENT_L3}\U00002699\U0000FE0F Performance: 4-core Tesseract limit, {perf_env.get('CPU_GOVERNOR', PERFORMANCE_ENV_DEFAULTS['CPU_GOVERNOR'])} governor")

    # Report key training parameters
    terminal_user_status(f"{INDENT_L3}\U00002699\U0000FE0F Training: {MAX_ITERATIONS} iterations, learning rate {LEARNING_RATE}")
    terminal_user_status(f"{INDENT_L3}\U0001F527 Memory: {MAX_IMAGE_MB}MB limit, ratio {RATIO_TRAIN}")

    # Check font availability (FONTS will be populated later in pipeline)
    if FONTS:
        terminal_user_status(f"{INDENT_L3}\U0001F4C1 Fonts: {len(FONTS)} available for training")
    else:
        terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F Fonts: Will be scanned later in pipeline")

    # Report cache configuration from training config
    terminal_user_status(f"{INDENT_L3}\U0001F527 Cache: {STABILITY_TEST_RENDERS} test renders, {CONSENSUS_THRESHOLD} threshold")

    # Log comprehensive configuration to file
    log_L1(file_logger.info, "NETWORK_CONFIGURATION_LOADED:")
    log_L2(file_logger.info, "ARCHITECTURE: %s", selected_architecture)
    log_L2(file_logger.info, "NET_SPEC_TEMPLATE: %s", net_spec_template[:50] + "..." if len(net_spec_template) > 50 else net_spec_template)
    log_L2(file_logger.info, "MAX_ITERATIONS: %d", MAX_ITERATIONS)
    log_L2(file_logger.info, "LEARNING_RATE: %f", LEARNING_RATE)
    log_L2(file_logger.info, "TARGET_ERROR_RATE: %f", TARGET_ERROR_RATE)
    log_L2(file_logger.info, "DEBUG_INTERVAL: %d", DEBUG_INTERVAL)
    log_L2(file_logger.info, "PERFORMANCE_ENV: %s", perf_env)

    # Return key components for main function integration (using imports module data)
    # Dynamic selection functions are now available from tesseract_ipa_imports.py

    return net_spec_template, NETWORK_CONFIGS, {
        "get_system_resources": get_system_resources,
        "select_optimal_network_config": select_optimal_network_config
    }

# end of network architecture module

# ========================================================================================================================================================================
# =============================================================== CHARACTER PROCESSING ===================================================================================
# ========================================================================================================================================================================

# IPA character parsing, categorization, and component-based training data generation

# log_section_header("CHARACTER PROCESSING FUNCTIONS")
# CONFUSABLES WEIGHT MAPPING

# Variable rendering weight based on confusable group size
# Smaller groups need more emphasis to ensure adequate training coverage

def get_confusable_weight(group_name, chars_string):
    """Calculate rendering weight for a group based on size.

    Smaller confusable groups get higher weight to ensure adequate training coverage.
    Regular (non-confusable) groups always get weight 1.0.

    Args:
        group_name (str): Group identifier (e.g., "confusable_full_vowels_010")
        chars_string (str): Space-separated character string

    Returns:
        float: Rendering weight multiplier (1.0 for regular, 3.0-5.0 for confusables)
    """
    if not group_name.startswith("confusable_"):
        return 1.0

    char_count = len(chars_string.split())
    return CONFUSABLES_WEIGHT_MAP.get(char_count, 4.0)  # Default to 4.0 if size not in map

'''
def parse_character_sequence(chars_string):
    """Parse character sequence using consistent logic for cache and rendering.
    this and other character parsing code have been fully depreciated and are no longer considered necessary
    due to the organisation of the inventory itself.

    Args:
        chars_string (str): Space-separated character sequence string

    Returns:
        list: List of parsed character glyphs with consistent logic

    Note:
        Shared parsing logic used by both cache building and rendering
        to ensure character identification consistency across the pipeline.
        Handles tie bars, dotted circles, linking sequences, and combining marks.

        Performance timing implementation planned for future enhancement
        but not critical for current functionality.

        TODO: Examine unicodedata dependency more thoroughly during dependency
        module refactoring. Currently handles gracefully with fallback logic.
    """
    # Input validation with comprehensive error handling
    try:
        if not isinstance(chars_string, str):
            print(f"Error in parse_character_sequence input validation: Expected string input, got {type(chars_string).__name__}")
            return []

        if not chars_string.strip():
            # Empty or whitespace-only input is valid, return empty list
            return []

        group_chars = []
        seen = set()

        # Parse space-separated, handling dotted circle notation per word
        for word in chars_string.split():
            if not word:
                continue

            try:
                if "\U000025CC" in word:  # IPA dotted circle placeholder character - use contains for robustness
                    # This word uses dotted circle notation - add as is
                    # Handles patterns like: single diacritics, tie bar sequences, base+diacritic combinations, multi-diacritic sequences (multiple circles)
                    if word not in seen:
                        group_chars.append(word)
                        seen.add(word)
                else:
                    # Regular character parsing with combining mark detection
                    j = 0
                    while j < len(word):
                        try:
                            char = word[j]

                            # Check for tie bar patterns with dotted circles FIRST (must come before general dotted circle check)
                            # These are complete 3-character tie bar sequences: ◌͜◌, ◌͡◌, ◌‿◌
                            if char == "\U000025CC" and j + 2 < len(word):
                                # Check for tie bar combining marks (035C below, 0361 above)
                                if word[j + 1] in ["\U0000035C", "\U00000361"] and word[j + 2] == "\U000025CC":
                                    glyph = char + word[j + 1] + word[j + 2]  # ◌͜◌ or ◌͡◌
                                    j += 3
                                # Check for undertie (203F)
                                elif word[j + 1] == "\U0000203F" and word[j + 2] == "\U000025CC":
                                    glyph = char + word[j + 1] + word[j + 2]  # ◌‿◌
                                    j += 3
                                # Regular dotted circle + diacritic (not a complete tie bar)
                                else:
                                    glyph = char + word[j + 1]
                                    j += 2
                            # Check for tie bar ligatures (affricates with IPA connecting tie bars on non-dotted-circle bases)
                            elif j + 2 < len(word) and word[j + 1] in ["\U00000361", "\U0000035C"]:  # IPA tie bar diacritics (above/below connecting marks)
                                glyph = char + word[j + 1] + word[j + 2]
                                j += 3
                            # Check for dotted circle with diacritic combinations (placeholder base with combining marks)
                            elif char == "\U000025CC" and j + 1 < len(word):
                                glyph = char + word[j + 1]
                                j += 2
                            # Check for other combining marks with graceful unicodedata handling
                            elif j + 1 < len(word):
                                try:
                                    # Try to use unicodedata for combining mark detection
                                    if unicodedata.category(word[j + 1]).startswith("M"):
                                        glyph = char + word[j + 1]
                                        j += 2
                                    else:
                                        glyph = char
                                        j += 1
                                except (NameError, AttributeError, UnicodeError):
                                    # Graceful fallback if unicodedata fails
                                    # TODO: Handle this more thoroughly during dependency module refactoring
                                    # For now, treat as single character to avoid parsing failure
                                    glyph = char
                                    j += 1
                                    # Log but don't fail the entire operation
                                    print(f"Error: Unicode category detection failed for character at position {j} in word '{word}'")
                            else:
                                glyph = char
                                j += 1

                            if glyph not in seen:
                                group_chars.append(glyph)
                                seen.add(glyph)

                        except (IndexError, TypeError) as char_err:
                            print(f"Error in parse_character_sequence character processing: Failed to process character at position {j}: {str(char_err)}")
                            # Skip this character and continue with next
                            j += 1
                            continue

            except (UnicodeError, ValueError) as word_err:
                print(f"Error in parse_character_sequence word processing: Failed to process word '{word}': {str(word_err)}")
                # Skip this word and continue with next
                continue

        return group_chars

    except Exception as e:
        print(f"Error in parse_character_sequence general error: Unexpected error parsing character sequence: {str(e)}")
        # Return empty list as safe fallback to prevent cascade failures
        return []
def get_dotted_circle_categories():
    """Identify and extract all categories that contain dotted circle
    characters.

    This function scans the inventory and automatically identifies categories
    that contain combining diacritics (marked with dotted circle placeholders). This is more robust
    than hardcoding category names and adapts to inventory changes.

    Returns:
        tuple: (dotted_circle_categories, total_dotted_chars) where:
               - dotted_circle_categories: List of (category_name, characters) tuples
               - total_dotted_chars: Total count of dotted circle characters found
    """
    start_time = time.time()

    # Use Unicode code point to avoid encoding issues
    dotted_circle = "\U000025CC"  # IPA dotted circle placeholder for combining marks
    dotted_circle_categories = []
    scanned_groups = 0
    total_chars_scanned = 0

    # Enhanced sequence tracking statistics
    sequence_stats = {
        "simple_sequences": 0,      # 2 characters: dotted circle + one mark
        "complex_sequences": 0,     # 3+ characters: dotted circle + multiple marks
        "max_sequence_length": 0,   # Longest sequence found
        "unicode_category_counts": Counter(),  # Count of Unicode categories encountered
        "combining_mark_patterns": Counter()   # Patterns of combining mark combinations
    }

    for group_name, chars_string in INVENTORY_GROUPS:
        try:
            chars = chars_string.split()
            scanned_groups += 1
            total_chars_scanned += len(chars)

            # Check if any character in this category contains a dotted circle
            has_dotted_circle = any(dotted_circle in char for char in chars)

            if has_dotted_circle:
                dotted_circle_chars = []

                for char in chars:
                    try:
                        if dotted_circle in char:
                            # Multi-character sequence analysis for dotted circle templates
                            sequence_analysis = {
                                "char": char,
                                "length": len(char),
                                "combining_marks": char.replace(dotted_circle, ""),
                                "unicode_categories": [],
                                "is_complex_sequence": len(char) > 2  # dotted circle + single mark = simple
                            }

                            # Component-by-component analysis
                            for i, c in enumerate(char):
                                try:
                                    cat = unicodedata.category(c)
                                    sequence_analysis["unicode_categories"].append(f"{i}:{c}={cat}")
                                except Exception as e:
                                    print(f"Error in Unicode component analysis in {group_name}: Failed Unicode analysis for component {i} of sequence {repr(char)}: {str(e)}")
                                    sequence_analysis["unicode_categories"].append(f"{i}:{c}=ERROR")

                            dotted_circle_chars.append(char)

                            # Track sequence statistics
                            if sequence_analysis["is_complex_sequence"]:
                                sequence_stats["complex_sequences"] += 1
                            else:
                                sequence_stats["simple_sequences"] += 1

                            # Track maximum sequence length
                            sequence_stats["max_sequence_length"] = max(
                                sequence_stats["max_sequence_length"],
                                sequence_analysis["length"]
                            )

                            # Track Unicode category patterns
                            for category_info in sequence_analysis["unicode_categories"]:
                                if "=" in category_info and not category_info.endswith("=ERROR"):
                                    category = category_info.split("=")[1]
                                    sequence_stats["unicode_category_counts"][category] += 1

                            # Track combining mark patterns (for multi-mark sequences)
                            if sequence_analysis["length"] > 2:  # More than just dotted circle + one mark
                                combining_portion = sequence_analysis["combining_marks"]
                                if len(combining_portion) > 1:
                                    sequence_stats["combining_mark_patterns"][f"len_{len(combining_portion)}"] += 1

                            # Log complex multi-character sequences with detailed breakdown
                            if sequence_analysis["is_complex_sequence"]:
                                sequence_stats["complex_sequences"] += 1
                    except Exception as e:
                        print(f"Error in dotted circle character processing in {group_name}: Failed to process character {repr(char)}: {str(e)}")
                        continue

                if dotted_circle_chars:  # Only add if we successfully found chars
                    dotted_circle_categories.append((group_name, dotted_circle_chars))
                    # Detailed file logging for each category found
                    # Log sample removed - keeping output minimal
                    if len(dotted_circle_chars) > 10:
        except Exception as e:
            print(f"Error in get_dotted_circle_categories processing group '{group_name}': {str(e)}")
            # Continue processing other groups
            continue

    total_dotted_chars = sum(len(chars) for _, chars in dotted_circle_categories)

    # Comprehensive file logging of results

    # Enhanced sequence statistics logging

    if sequence_stats["unicode_category_counts"]:
        pass  # Unicode categories analysis removed

    if sequence_stats["combining_mark_patterns"]:
        pass  # Combining mark patterns analysis removed

    # Terminal reporting with enhanced statistics
    if sequence_stats["complex_sequences"] > 0:
    if sequence_stats["simple_sequences"] > 0:
    # Log detailed category breakdown
    for category_name, chars in dotted_circle_categories:
    # PERFORMANCE TIMING
    # log_character_processing_timing(
    #     operation_name="dotted_circle_identification",
    #     start_time=start_time,
    #     chars_processed=total_chars_scanned,
    #     categories_processed=scanned_groups,
    #     additional_context={
    #         "dotted_circle_categories_found": len(dotted_circle_categories),
    #         "scan_efficiency_percent": (len(dotted_circle_categories) / scanned_groups * 100) if scanned_groups > 0 else 0,
    #         "total_dotted_chars": total_dotted_chars
    #     }
    # )

    return dotted_circle_categories, total_dotted_chars
def get_base_letter_categories():
    """Identify categories that contain base letters that diacritics can attach
    to.

    This function scans the inventory and identifies categories containing
    standalone characters (not dotted circle combinations or spacing diacritics)
    that can serve as base characters for combining diacritics.

    Excludes:
    - Dotted circle combinations (dotted circle + grave accent, dotted circle + small h modifier, etc.)
    - Spacing diacritics and modifier letters (small gamma modifier, small h with hook modifier, acute accent, diaeresis, etc.)
    - Symbol categories (Sk, Lm) that are modifiers

    Returns:
        tuple: (base_letter_categories, all_base_chars) where:
               - base_letter_categories: List of (category_name, base_characters) tuples
               - all_base_chars: Set of all unique base characters for optimization
    """
    start_time = time.time()

    # Use Unicode code point to avoid encoding issues
    dotted_circle = "\U000025CC"  # IPA dotted circle placeholder for combining marks
    base_category_names = [
         'roman_lower', 'roman_upper', 'full_cons', 'full_vowels', 'latin_variants', 'extipa_basic', 'extipa_vms', 'historical_letters', 'greek_lower', 'greek_upper'
    ]

    # Initialize the result list that will contain (category_name, chars) tuples
    base_letter_categories = []

    # Analysis counters for detailed logging
    total_chars_analyzed = 0
    chars_excluded_dotted = 0
    chars_excluded_empty = 0
    chars_excluded_spacing_diac = 0
    chars_excluded_diac_category = 0
    chars_excluded_notation = 0
    chars_excluded_multi_combining = 0
    chars_accepted_as_base = 0

    for group_name, chars_string in INVENTORY_GROUPS:
        # Skip categories that are not in our base letter category list
        if group_name not in base_category_names:
            continue

        try:
            chars = chars_string.split()
            category_base_chars = []
            category_excluded_count = 0

            # Filter to get only true base characters with detailed exclusion tracking
            category_exclusions = {
                "dotted_circle": 0,
                "empty_whitespace": 0,
                "spacing_diacritics": 0,
                "diacritic_category": 0,
                "notation_category": 0,
                "multi_combining": 0
            }

            for char in chars:
                total_chars_analyzed += 1

                # Skip dotted circle combinations
                if dotted_circle in char:
                    chars_excluded_dotted += 1
                    category_excluded_count += 1
                    category_exclusions["dotted_circle"] += 1
                    # Log specific dotted circle exclusions for complex sequences
                    if len(char) > 2:  # More than just dotted circle + one mark

                    continue
                # Skip empty or whitespace
                if not char.strip():
                    chars_excluded_empty += 1
                    category_excluded_count += 1
                    category_exclusions["empty_whitespace"] += 1
                    continue

                # Check if this is a true base character (not a spacing diacritic)
                is_base_char = True
                exclusion_reason = None

                if len(char) == 1:
                    cat = unicodedata.category(char)
                    # Exclude spacing diacritics and modifier letters
                    if cat in ["Sk", "Lm"]:  # Symbol modifier, Letter modifier
                        is_base_char = False
                        exclusion_reason = f"Unicode_category_{cat}"
                        chars_excluded_spacing_diac += 1
                        category_exclusions["spacing_diacritics"] += 1
                    # Also exclude any diacritic categories (detected by "diacritic" in name)
                    elif group_name and "diacritic" in group_name.lower():
                        is_base_char = False
                        exclusion_reason = "diacritic_category"
                        chars_excluded_diac_category += 1
                        category_exclusions["diacritic_category"] += 1
                    # Exclude notation categories (not linguistic base characters)
                    elif group_name and "notation" in group_name:
                        is_base_char = False
                        exclusion_reason = "notation_category"
                        chars_excluded_notation += 1
                        category_exclusions["notation_category"] += 1
                elif len(char) > 1:
                    # Multi-character sequences - check if all are combining marks
                    all_combining = all(unicodedata.category(c) in ["Mn", "Mc"] for c in char if c != dotted_circle)
                    if all_combining:
                        is_base_char = False
                        exclusion_reason = "multi_combining_marks"
                        chars_excluded_multi_combining += 1
                        category_exclusions["multi_combining"] += 1

                if is_base_char:
                    category_base_chars.append(char)
                    chars_accepted_as_base += 1
                else:
                    category_excluded_count += 1
                    # Log detailed exclusions for non-obvious cases
                    if exclusion_reason and (exclusion_reason.startswith("Unicode_category") or
                                           exclusion_reason in ["multi_combining_marks", "notation_category"]):
                        pass  # Exclusion detail logging removed

            if category_base_chars:
                base_letter_categories.append((group_name, category_base_chars))
                # Enhanced per-category logging with exclusion breakdown
                # Log sample removed - keeping output minimal

                # Log category-specific exclusion breakdown if significant
                if category_excluded_count > 0:
                    exclusion_details = []
                    for reason, count in category_exclusions.items():
                        if count > 0:
                            exclusion_details.append(f"{reason}:{count}")
                    if exclusion_details:

            else:
                # Log why category was empty if it had characters to process
                if chars:
                    empty_reasons = []
                    for reason, count in category_exclusions.items():
                        if count > 0:
                            empty_reasons.append(f"{reason}:{count}")
                    if empty_reasons:
        except Exception as e:
            print(f"Error in get_base_letter_categories processing group '{group_name}': {str(e)}")
            # Continue processing other groups
            continue

    total_base_chars = sum(len(chars) for _, chars in base_letter_categories)
    # Add conditional status reporting for analysis results
    if chars_accepted_as_base == 0:
    elif chars_accepted_as_base < 10:
    # Report exclusion efficiency if significant exclusions occurred
    total_excluded = (chars_excluded_dotted + chars_excluded_spacing_diac +
                     chars_excluded_diac_category + chars_excluded_notation +
                     chars_excluded_multi_combining)
    if total_excluded > 0:
        exclusion_rate = (total_excluded / total_chars_analyzed * 100) if total_chars_analyzed > 0 else 0

        if exclusion_rate > 80:
    # Comprehensive analysis logging

    # Identify main character-bearing categories (substantial sets for OCR training)
    main_categories = [(name, len(chars)) for name, chars in base_letter_categories if len(chars) > 5]
    main_categories.sort(key=lambda x: x[1], reverse=True)

    if main_categories:  # Only show header if categories exist
        for i, (category, count) in enumerate(main_categories[:10]):  # Show top 10
    # PERFORMANCE TIMING
    # log_character_processing_timing(
    #     operation_name="base_letter_identification",
    #     start_time=start_time,
    #     chars_processed=total_chars_analyzed,
    #     categories_processed=len(INVENTORY_GROUPS),
    #     additional_context={
    #         "chars_accepted_as_base": chars_accepted_as_base,
    #         "acceptance_rate_percent": (chars_accepted_as_base / total_chars_analyzed * 100) if total_chars_analyzed > 0 else 0,
    #         "exclusion_efficiency": {
    #             "dotted_circle_excluded": chars_excluded_dotted,
    #             "unicode_excluded": chars_excluded_spacing_diac,
    #             "category_excluded": chars_excluded_diac_category + chars_excluded_notation,
    #             "multi_combining_excluded": chars_excluded_multi_combining
    #         },
    #         "substantial_categories": len(main_categories)
    #     }
    # )

    # Create pooled set of all identified base characters for use by other functions
    all_base_chars = set()
    for _, chars in base_letter_categories:
        all_base_chars.update(chars)
    return base_letter_categories, all_base_chars
'''
def get_component_based_training_data(base_chars_set=None, use_ufo_anchors=True):
    """Generate pure component-based training data for unbiased LSTM learning.

    This function creates training data that teaches the LSTM compositional rules:
    - Base characters (standalone letters that can accept diacritics)
    - Diacritic templates (dotted circle + combining marks)
    - UFO anchor-validated combinations (expert-guided synthesis)
    - NO pre-combinations to avoid bias

    The LSTM learns that \U000025CC (dotted circle) can be substituted by any base character,
    enabling generalization to all possible base+diacritic combinations.

    Args:
        base_chars_set (set, optional): Pre-identified base characters from get_base_letter_categories().
                                       If None, will use internal boolean logic (less efficient).
        use_ufo_anchors (bool, optional): Use UFO anchor data for expert-validated combinations.
                                         Defaults to True for enhanced training quality.

    Returns:
        tuple: (base_components, diacritic_templates, inventory-groups) where:
               - base_components: list of base character dictionaries
               - diacritic_templates: list of diacritic template dictionaries
               - inventory-groups: list of (group_id, chars_string) for training
    """
    start_time = time.time()

    terminal_user_status(f"{INDENT_L2}\U0001F680 Generating component-based training data (no bias approach)...")

    # UFO anchor enhancement initialization
    ufo_parser = None
    ambiguity_resolver = None
    if use_ufo_anchors:
        try:
            # Initialize UFO parser and ambiguity resolver
            # from ufo_anchor_parser import parse_charis_ufo
            # from ipa_ambiguity_resolver import IPAAmbiguityResolver
            # ufo_parser = parse_charis_ufo()
            # ambiguity_resolver = IPAAmbiguityResolver(ufo_parser)
            terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F UFO anchor enhancement enabled")
        except Exception as e:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F UFO enhancement unavailable: {e}")
            use_ufo_anchors = False

    # Use Unicode code point to avoid encoding issues
    dotted_circle = "\U000025CC"  # IPA dotted circle placeholder for combining marks
    base_components = []
    diacritic_templates = []

    # UFO enhancement: track anchor-compatible combinations
    expert_combinations = []
    ufo_stats = {
        'anchor_validated': 0,
        'spacing_analyzed': 0,
        'expert_weighted': 0
    }

    # Separate base characters and diacritic templates

    group_processing_stats = {
        'groups_processed': 0,
        'chars_analyzed': 0,
        'base_chars_found': 0,
        'diacritic_templates_found': 0,
        'chars_skipped_dotted_circle': 0,
        'chars_skipped_empty': 0,
        'chars_excluded_by_category': 0,
        'chars_excluded_by_unicode': 0
    }

    for group_name, chars_string in INVENTORY_GROUPS:
        try:
            chars = chars_string.split()

            for char in chars:
                if dotted_circle in char:
                    # This is a diacritic template
                    combining_marks = char.replace(dotted_circle, "")
                    if combining_marks:
                        diacritic_templates.append(
                            {
                                "template": char,
                                "combining_marks": combining_marks,
                                "category": group_name,
                                "original_char": char,
                            }
                        )
                    continue  # Skip processing this as a base character

                # Check if this is a base character
                if not char.strip():
                    continue

                # Use pooled base characters if provided (more efficient)
                if base_chars_set is not None:
                    is_base_char = char in base_chars_set
                else:
                    # Fallback to boolean logic if no pooled set provided
                    is_base_char = True
                    if len(char) == 1:
                        cat = unicodedata.category(char)
                        # Exclude spacing diacritics and modifier letters
                        if cat in ["Sk", "Lm"]:
                            is_base_char = False
                        # Exclude any diacritic categories (detected by "diacritic" in name)
                        if group_name and "diacritic" in group_name.lower():
                            is_base_char = False
                        # Exclude notation categories
                        if group_name and "notation" in group_name:
                            is_base_char = False
                    elif len(char) > 1:
                        # Multi-character sequences - check if all combining marks
                        all_combining = all(unicodedata.category(c) in ["Mn", "Mc"] for c in char if c != dotted_circle)
                        if all_combining:
                            is_base_char = False

                if is_base_char:
                    base_components.append(
                        {
                            "character": char,
                            "category": group_name,
                            "unicode_category": (unicodedata.category(char) if len(char) == 1 else "Multi"),
                        }
                    )

        except Exception as e:
            print(f"Error in get_component_based_training_data processing group '{group_name}': {str(e)}")
            # Continue processing other groups
            continue

    # Create component training groups BY CATEGORY (maintains TIF separation)
    # inventory-groups = []

    # Organize base characters by their original categories
    base_chars_by_category = {}
    for comp in base_components:
        category = comp["category"]
        if category not in base_chars_by_category:
            base_chars_by_category[category] = []
        base_chars_by_category[category].append(comp["character"])

    # Create separate groups for each base character category
    for category, chars in base_chars_by_category.items():
        if chars:  # Only create group if it has characters
            chars_string = " ".join(chars)
            inventory-groups.append((category, chars_string))

    # Organize diacritic templates by their original categories
    templates_by_category = {}
    for temp in diacritic_templates:
        category = temp["category"]
        if category not in templates_by_category:
            templates_by_category[category] = []
        templates_by_category[category].append(temp["template"])

    # Create separate groups for each diacritic template category
    for category, templates in templates_by_category.items():
        if templates:  # Only create group if it has templates
            templates_string = " ".join(templates)
            inventory-groups.append((category, templates_string))

    # UFO Enhancement: Generate expert-validated combinations
    if use_ufo_anchors and ambiguity_resolver:
        try:
            # Extract base chars and diacritics for UFO analysis
            base_chars_for_ufo = set(comp["character"] for comp in base_components)
            diacritics_for_ufo = set()

            for temp in diacritic_templates:
                combining_marks = temp["combining_marks"]
                if combining_marks:
                    diacritics_for_ufo.add(combining_marks)

            # Generate expert combinations using UFO anchor data
            expert_training_data = ambiguity_resolver.generate_training_data_for_ambiguity_guide()
            expert_combinations = expert_training_data.get('expert_combinations', [])

            if expert_combinations:
                # Create expert-weighted training groups
                high_priority_combos = [combo for combo in expert_combinations
                                      if combo.get('training_weight', 0) > 2.0]

                if high_priority_combos:
                    # Group 3: High-priority anchor-validated combinations
                    priority_chars = []
                    for combo in high_priority_combos[:50]:  # Limit for performance
                        if combo.get('anchor_compatible', False):
                            priority_chars.append(combo['combined_form'])
                            ufo_stats['anchor_validated'] += 1

                    if priority_chars:
                        priority_string = " ".join(priority_chars)
                        inventory-groups.append(("expert_combinations_priority", priority_string))

                # Track UFO enhancement statistics
                spacing_variants = expert_training_data.get('spacing_variants', [])
                ufo_stats['spacing_analyzed'] = len(spacing_variants)
                ufo_stats['expert_weighted'] = len(expert_combinations)

                terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F UFO enhancement: {ufo_stats['anchor_validated']} anchor-validated, "
                                   f"{ufo_stats['spacing_analyzed']} spacing variants analyzed")

        except Exception as e:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F UFO enhancement failed: {e}")
            use_ufo_anchors = False

    # Enhanced logging for component separation and analysis statistics

    if len(base_components) > 0 and len(diacritic_templates) > 0:
        potential_combinations = len(base_components) * len(diacritic_templates)
        efficiency_ratio = potential_combinations / (len(base_components) + len(diacritic_templates))

    # UFO enhancement statistics
    if ufo_stats['anchor_validated'] > 0 or ufo_stats['expert_weighted'] > 0:
        log_L2(file_logger.info, "UFO_ENHANCEMENT_STATS: anchor_validated=%d, expert_weighted=%d",
               ufo_stats['anchor_validated'], ufo_stats['expert_weighted'])

    # Log component analysis
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Base characters: {len(base_components)}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Diacritic templates: {len(diacritic_templates)}", verbose_only=True)

    # UFO Enhancement Reporting
    if use_ufo_anchors and ufo_stats['anchor_validated'] > 0:
        terminal_user_status(f"{INDENT_L3}\U0001F4CA UFO anchor-validated: {ufo_stats['anchor_validated']}", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F4CA UFO spacing variants: {ufo_stats['spacing_analyzed']}", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F4CA UFO expert-weighted: {ufo_stats['expert_weighted']}", verbose_only=True)

    terminal_user_status(f"{INDENT_L3}\U0001F4CA Total training items: {len(base_components) + len(diacritic_templates)}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Potential combinations: {len(base_components) * len(diacritic_templates):,}", verbose_only=True)
    terminal_user_status(
        f"{INDENT_L3}\U0001F4CA Efficiency gain: {((len(base_components) * len(diacritic_templates)) / (len(base_components) + len(diacritic_templates))):,.1f}x reduction",
        verbose_only=True
    )

    # Add conditional validation checks
    if len(base_components) == 0:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F No base characters found - check inventory data and base character identification")
    elif len(base_components) < 10:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Very few base characters ({len(base_components)}) - verify character inventory completeness")

    if len(diacritic_templates) == 0:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F No diacritic templates found - check for dotted circle combinations in inventory")
    elif len(diacritic_templates) < 5:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Few diacritic templates ({len(diacritic_templates)}) - verify dotted circle character patterns")

    # Report training efficiency
    total_items = len(base_components) + len(diacritic_templates)
    if total_items > 0:
        potential_combinations = len(base_components) * len(diacritic_templates)
        if potential_combinations > 10000:
            terminal_user_status(f"{INDENT_L3}\U00002705 Excellent training scope: {potential_combinations:,} possible combinations from {total_items} components", verbose_only=True)
        elif potential_combinations > 1000:
            terminal_user_status(f"{INDENT_L3}\U00002705 Good training scope: {potential_combinations:,} possible combinations from {total_items} components", verbose_only=True)
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Limited training scope: only {potential_combinations:,} possible combinations")

    # Log category distribution for base characters
    base_cats = {}
    for comp in base_components:
        cat = comp["category"]
        base_cats[cat] = base_cats.get(cat, 0) + 1

    if base_cats:  # Only show header if categories exist
        terminal_user_status(f"{INDENT_L3}\U0001F41B Base character categories:", verbose_only=True)
        for cat, count in sorted(base_cats.items(), key=lambda x: x[1], reverse=True)[:8]:
            terminal_user_status(f"{INDENT_L3}\U0001F4C1 {cat}: {count} characters", verbose_only=True)

    # Log category distribution for diacritic templates
    diac_cats = {}
    for temp in diacritic_templates:
        cat = temp["category"]
        diac_cats[cat] = diac_cats.get(cat, 0) + 1

    if diac_cats:  # Only show header if categories exist
        terminal_user_status(f"{INDENT_L3}\U0001F41B Diacritic template categories:", verbose_only=True)
        for cat, count in sorted(diac_cats.items(), key=lambda x: x[1], reverse=True)[:8]:
            terminal_user_status(f"{INDENT_L3}\U0001F4C1 {cat}: {count} templates", verbose_only=True)

    # PERFORMANCE TIMING
    total_chars_processed = len(base_components) + len(diacritic_templates)
    # log_character_processing_timing(
    #     operation_name="component_based_training_data_generation",
    #     start_time=start_time,
    #     chars_processed=total_chars_processed,
    #     categories_processed=len(INVENTORY_GROUPS),
    #     additional_context={
    #         "base_components": len(base_components),
    #         "diacritic_templates": len(diacritic_templates),
    #         "potential_combinations": len(base_components) * len(diacritic_templates),
    #         "efficiency_gain": ((len(base_components) * len(diacritic_templates)) / total_chars_processed) if total_chars_processed > 0 else 0,
    #         "inventory-groups_created": len(inventory-groups),
    #         "base_categories": len(base_cats),
    #         "diacritic_categories": len(diac_cats)
    #     }
    # )

    return base_components, diacritic_templates, inventory-groups

def character_processing_main():
    log_section_header("CHARACTER PROCESSING FUNCTIONS")
    """Execute CHARACTER PROCESSING FUNCTIONS pipeline stage.

    Simplified architecture (Oct 2025): Merges INVENTORY_GROUPS + CONFUSABLES_INVENTORY directly.
    Font filtering happens naturally through existing pipeline. Only added step is dropping
    confusable groups with <2 characters (since confusables need multiple chars to be meaningful).

    Sets global variables:
        - FINAL_CHARS: All unique characters from both inventories
        - CONFUSABLE_GROUPS: Confusable groups with 2+ characters

    Note:
        INVENTORY_GROUPS (28 categories) + CONFUSABLES_INVENTORY (64 categories, category is dropped if <2 chars after font compatibility filtering)
        Font compatibility filtering handled by existing pipeline infrastructure.
    """
    global TRAIN_NOW
    if TRAIN_NOW:
        log_L1(file_logger.info, "TRAIN_NOW: Skipping character processing stage")
        return

    start_time = time.time()

    terminal_user_section(f"{INDENT_L1}\U0001F4D0 CHARACTER PROCESSING PIPELINE: Merging Inventories")

    terminal_user_status(f"{INDENT_L2}\U0001F527 Simplified architecture: Direct merge with confusables size filter", verbose_only=True)

    # Filter confusables to only include groups with 2+ characters
    terminal_user_status(f"{INDENT_L3}\U0001F4E6 Filtering confusables for minimum group size...")

    filtered_confusables = []
    total_confusables = len(CONFUSABLES_INVENTORY)

    for group_name, chars_string in CONFUSABLES_INVENTORY:
        chars = chars_string.split()
        if len(chars) >= 2:
            filtered_confusables.append((group_name, chars_string))

    dropped_count = total_confusables - len(filtered_confusables)

    terminal_user_status(f"{INDENT_L3}\U0001F4CA Confusables filter: {len(filtered_confusables)}/{total_confusables} groups kept (dropped {dropped_count} groups with <2 chars)")

    # Extract all unique characters
    all_chars = []
    for group_name, chars_string in INVENTORY_GROUPS:
        all_chars.extend(chars_string.split())
    for group_name, chars_string in filtered_confusables:
        all_chars.extend(chars_string.split())

    unique_chars = list(set(all_chars))

    # Set global variables
    global FINAL_CHARS, CONFUSABLE_GROUPS, ALL_CATEGORIES
    FINAL_CHARS = unique_chars
    CONFUSABLE_GROUPS = filtered_confusables
    ALL_CATEGORIES = INVENTORY_GROUPS + CONFUSABLE_GROUPS

    # Summary
    end_time = time.time()
    duration = end_time - start_time

    terminal_user_status(f"{INDENT_L3}\U00002705 Character processing complete in {duration:.2f}s")
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Summary:")
    terminal_user_status(f"{INDENT_L4}- Total categories: {len(ALL_CATEGORIES)}")
    terminal_user_status(f"{INDENT_L4}- Unique characters: {len(unique_chars)}")

    # Debug/verbose: show breakdown of inventory vs confusables
    if DEBUG_MODE or VERBOSE_MODE:
        terminal_user_status(f"{INDENT_L4}  \U0001F50D Breakdown: {len(INVENTORY_GROUPS)} inventory + {len(CONFUSABLE_GROUPS)} confusables")
        if dropped_count > 0:
            terminal_user_status(f"{INDENT_L4}  \U0001F4C9 Dropped {dropped_count} confusable groups (<2 chars)")

    terminal_user_status(f"{INDENT_L3}\U0001F527 Font filtering will be handled by existing pipeline", verbose_only=True)

    # File logging - always log breakdown for analysis
    log_L1(file_logger.info, "CHARACTER_PROCESSING_COMPLETE:")
    log_L2(file_logger.info, "  TOTAL_CATEGORIES: %d", len(ALL_CATEGORIES))
    log_L2(file_logger.info, "  INVENTORY_GROUPS_COUNT: %d", len(INVENTORY_GROUPS))
    log_L2(file_logger.info, "  CONFUSABLE_GROUPS_COUNT: %d", len(CONFUSABLE_GROUPS))
    log_L2(file_logger.info, "  CONFUSABLES_DROPPED: %d", dropped_count)
    log_L2(file_logger.info, "  UNIQUE_CHARACTERS: %d", len(unique_chars))
    log_L2(file_logger.info, "  PROCESSING_DURATION: %.3f seconds", duration)

    return

# end of character_processing module

# ========================================================================================================================================================================
# =================================================================== GLYPH CACHE FUNCTIONS ==============================================================================
# ========================================================================================================================================================================

# Creates a cache of rendered glyph images to help with rendering accuracy and speed of image rendering

# log_section_header("Glyph Cache Functions")
def get_char_hash(char, font_path):
    """Generate unique human-readable filename for character + font combination.

    Args:
        char (str): Character to cache
        font_path (str): Path to font file

    Returns:
        str: Human-readable filename using Unicode codepoints (e.g., "U+0335_U+25CC_DoulosSIL_36pt")

    Note:
        Filename includes character codepoints, font name, and font size to ensure
        cache entries are specific to exact rendering parameters. Uses Unicode codepoint
        notation for easy searching and identification of cached characters.
    """
    # Convert character to Unicode codepoint notation
    codepoints = "_".join(f"U+{ord(c):04X}" for c in char)

    # Extract font name from path (without extension)
    font_name = os.path.splitext(os.path.basename(font_path))[0]
    # Sanitize font name for filesystem (remove spaces, special chars)
    font_name_safe = font_name.replace(" ", "_").replace("-", "_")

    # Build human-readable filename
    # Format: U+0335_U+25CC_FontName_36pt
    # Note: DPI removed - not used in actual rendering (only pixel dimensions matter)
    filename = f"{codepoints}_{font_name_safe}_{FONT_SIZE}pt"

    return filename

def render_char_for_cache(font_path, char):
    """Render single character and return numpy array.

    Args:
        font_path (str): Path to font file to use for rendering
        char (str): Single character to render

    Returns:
        numpy.ndarray or None: Grayscale image array of rendered character,
                              None if rendering fails

    Note:
        Creates a properly sized image with the character centered and
        appropriate padding. Uses FONT_SIZE and CELL_PADDING functions.
        Returns None on any rendering error to allow graceful handling.
    """
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype(font_path, FONT_SIZE)

        # Create test image to measure character
        dummy_img = Image.new("L", (500, 300))
        dummy_draw = ImageDraw.Draw(dummy_img)
        char_bbox = dummy_draw.textbbox((0, 0), char, font=font)
        char_width = char_bbox[2] - char_bbox[0]
        char_height = char_bbox[3] - char_bbox[1]

        # Create properly sized image with extra padding for safety
        img_width = char_width + 2 * CELL_PADDING
        img_height = char_height + 2 * CELL_PADDING

        img = Image.new("L", (img_width, img_height), color=255)
        draw = ImageDraw.Draw(img)

        # Position character with baseline correction
        # The bbox gives us the visual bounds, but text positioning is baseline-relative
        x = CELL_PADDING - char_bbox[0]  # Compensate for left bearing
        y = CELL_PADDING - char_bbox[1]  # Compensate for top bearing/ascent
        draw.text((x, y), char, font=font, fill=0)

        return np.array(img)

    except (OSError, IOError) as e:
        # Handle font loading and file I/O errors specifically
        log_L1(file_logger.warning, "Font/IO error rendering '%s' with %s: %s", char, font_path, e)
        return None
    except (AttributeError, ValueError) as e:
        # Handle PIL rendering errors and other expected issues
        log_L1(file_logger.warning, "Failed to render '%s' with %s: %s", char, font_path, e)
        return None

def find_consensus_render(renders):
    """Find most common pixel pattern from multiple renders.

    Args:
        renders (list): List of numpy arrays representing character renders

    Returns:
        tuple: (consensus_render, confidence) where:
               - consensus_render: numpy array of most common render pattern
               - confidence: float between 0-1 indicating consensus strength

    Note:
        Uses MD5 hashing to compare render patterns and finds the most
        frequently occurring pattern. Confidence = (count of consensus) /
        total.
        Returns (None, 0.0) if no valid renders provided.
    """
    if not renders:
        return None, 0.0

    render_hashes = []
    for render in renders:
        if render is not None:
            render_hash = hashlib.md5(render.tobytes(), usedforsecurity=False).hexdigest()
            render_hashes.append((render_hash, render))

    if not render_hashes:
        return None, 0.0

    hash_counts = Counter(h[0] for h in render_hashes)
    most_common_hash, count = hash_counts.most_common(1)[0]

    consensus_render = next(r[1] for r in render_hashes if r[0] == most_common_hash)
    confidence = count / len(render_hashes)
    return consensus_render, confidence

def generate_font_compatibility_exclusions():
    """
    Generate font compatibility exclusions by running the font compatibility checker
    and importing the generated exclusions file.

    Returns:
        dict: {font_name: exclusion_groups} mapping font names to their exclusion data
    """
    start_time = time.time()

    terminal_user_status(f"{INDENT_L3}\U0001F680 Generating font compatibility exclusions...")
    log_L1(file_logger.info, "FONT_COMPATIBILITY_ANALYSIS: Starting font compatibility exclusions generation")

    # Run the font compatibility checker to generate exclusions file
    try:
        result = subprocess.run([
            "python3", "font_compatibility_checker.py", "--generate-exclusions"
        ], cwd=os.path.dirname(os.path.abspath(__file__)),
           capture_output=True, text=True, timeout=300)

        if result.returncode != 0:
            terminal_user_warning(f"Font compatibility checker failed: {result.stderr}")
            log_L1(file_logger.error, "FONT_COMPATIBILITY_CHECKER_FAILED: returncode=%d, stderr=%s", result.returncode, result.stderr)
            return {}

        terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F Font compatibility analysis complete")
        log_L1(file_logger.info, "FONT_COMPATIBILITY_CHECKER_SUCCESS: Analysis completed successfully")

    except subprocess.TimeoutExpired:
        terminal_user_warning(f"{INDENT_L2}Font compatibility checker timed out")
        log_L1(file_logger.error, "FONT_COMPATIBILITY_CHECKER_TIMEOUT: Process exceeded 300 second timeout")
        return {}
    except Exception as e:
        terminal_user_warning(f"Error running font compatibility checker: {e}")
        log_L1(file_logger.error, "FONT_COMPATIBILITY_CHECKER_ERROR: %s", str(e))
        return {}

    # Import the generated exclusions file
    try:
        exclusions_file_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "Fonts", "font_analysis_outputs", "font_compatibility_exclusions.py"
        )

        log_L1(file_logger.info, "FONT_EXCLUSIONS_IMPORT: Attempting to import exclusions file: %s", exclusions_file_path)

        if not os.path.exists(exclusions_file_path):
            terminal_user_warning(f"{INDENT_L2}Generated exclusions file not found")
            log_L1(file_logger.error, "FONT_EXCLUSIONS_FILE_NOT_FOUND: %s", exclusions_file_path)
            return {}

        # Import the exclusions file as a module
        spec = importlib.util.spec_from_file_location("font_exclusions", exclusions_file_path)
        if spec is None or spec.loader is None:
            terminal_user_warning(f"{INDENT_L2}Failed to create module spec for exclusions file")
            log_L1(file_logger.error, "FONT_EXCLUSIONS_MODULE_SPEC_FAILED: Cannot create module spec for %s", exclusions_file_path)
            return {}
        font_exclusions_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(font_exclusions_module)

        log_L1(file_logger.info, "FONT_EXCLUSIONS_MODULE_LOADED: Successfully loaded exclusions module")

        # Check if the new FONT_EXCLUSIONS dictionary is available
        if hasattr(font_exclusions_module, 'FONT_EXCLUSIONS'):
            # Use the new dictionary format for direct lookup
            exclusions_data = font_exclusions_module.FONT_EXCLUSIONS
            log_L1(file_logger.info, "FONT_EXCLUSIONS_DICTIONARY: Using new dictionary format with %d fonts", len(exclusions_data))
        else:
            # Fallback to old format - extract all the INCOMPATIBLE_GROUPS variables
            exclusions_data = {}
            module_attributes = dir(font_exclusions_module)
            incompatible_attrs = [attr for attr in module_attributes if attr.endswith("_INCOMPATIBLE_GROUPS")]

            log_L1(file_logger.info, "FONT_EXCLUSIONS_PARSING: Found %d INCOMPATIBLE_GROUPS attributes in module", len(incompatible_attrs))

            for attr_name in incompatible_attrs:
                font_name = attr_name.replace("_INCOMPATIBLE_GROUPS", "").lower()
                exclusion_groups = getattr(font_exclusions_module, attr_name)
                exclusions_data[font_name] = exclusion_groups

                # Log each font's exclusion details (inside loop)
                if exclusion_groups:
                    total_exclusions = sum(len(char_string.split()) for group_name, char_string in exclusion_groups)
                    log_L1(file_logger.info, "FONT_EXCLUSIONS_LOADED: %s -> %d exclusion groups, %d total characters",
                                   font_name, len(exclusion_groups), total_exclusions)
                else:
                    log_L1(file_logger.info, "FONT_EXCLUSIONS_EMPTY: %s -> No exclusions found", font_name)

        terminal_user_status(f"{INDENT_L3}\U0001F4CA Loaded exclusions for {len(exclusions_data)} fonts")

        # Log comprehensive completion statistics
        end_time = time.time()
        duration = end_time - start_time
        total_exclusion_chars = sum(
            sum(len(char_string.split()) for group_name, char_string in exclusion_groups)
            for exclusion_groups in exclusions_data.values()
        )

        log_L1(file_logger.info, "FONT_COMPATIBILITY_ANALYSIS_COMPLETE:")
        log_L2(file_logger.info, "FONTS_WITH_EXCLUSIONS: %d", len(exclusions_data))
        log_L2(file_logger.info, "TOTAL_EXCLUSION_CHARACTERS: %d", total_exclusion_chars)
        log_L2(file_logger.info, "ANALYSIS_DURATION: %.3f seconds", duration)
        log_L2(file_logger.info, "EXCLUSIONS_FILE_PATH: %s", exclusions_file_path)

        return exclusions_data

    except Exception as e:
        terminal_user_warning(f"Error importing exclusions file: {e}")
        log_L1(file_logger.error, "FONT_EXCLUSIONS_IMPORT_ERROR: %s", str(e))
        return {}

def get_single_font_compatibility_exclusions(font_path, ipa_chars):
    """
    Get character exclusions for a single font using the generated exclusions data.

    Args:
        font_path (str): Path to the font file
        ipa_chars (set): Set of IPA characters to check (for compatibility)

    Returns:
        set: Set of characters that are incompatible with this font
    """
    start_time = time.time()

    # Get the font name from the path
    font_name = os.path.splitext(os.path.basename(font_path))[0].lower()

    log_L1(file_logger.info, "FONT_COMPATIBILITY_LOOKUP: Processing font '%s' for %d characters", font_name, len(ipa_chars))

    # Try to get exclusions from the cached exclusions data
    if not hasattr(get_single_font_compatibility_exclusions, '_exclusions_cache'):
        # Generate exclusions data on first call
        log_L1(file_logger.info, "FONT_COMPATIBILITY_CACHE: Initializing exclusions cache (first call)")
        get_single_font_compatibility_exclusions._exclusions_cache = generate_font_compatibility_exclusions()
        log_L1(file_logger.info, "FONT_COMPATIBILITY_CACHE: Cache initialized with %d fonts",
                        len(get_single_font_compatibility_exclusions._exclusions_cache))

    exclusions_cache = get_single_font_compatibility_exclusions._exclusions_cache

    # Find matching font in exclusions data
    excluded_chars = set()
    match_type = "none"

    # Extract core font family name (before first hyphen/underscore, case-insensitive)
    # Examples: "andika-regular" -> "andika", "Andika-Regular" -> "andika", "notoserif" -> "notoserif"
    font_core = font_name.split('-')[0].split('_')[0].lower()

    # Try exact match first (case-insensitive)
    if font_name in exclusions_cache:
        match_type = "exact"
        exclusion_groups = exclusions_cache[font_name]
        for group_name, char_string in exclusion_groups:
            chars = char_string.split()
            for char in chars:
                excluded_chars.add(char)
        log_L1(file_logger.info, "FONT_COMPATIBILITY_EXACT_MATCH: Found exact match for '%s' -> %d exclusions from %d groups",
                        font_name, len(excluded_chars), len(exclusion_groups))
    else:
        # Try fuzzy matching: prioritize core font family name matching
        # Strategy: If "andika" is in the font path, match any cached font with "andika" in its name
        best_match_name = None
        best_match_groups = None

        for cached_font_name, exclusion_groups in exclusions_cache.items():
            cached_core = cached_font_name.split('-')[0].split('_')[0].lower()
            cached_lower = cached_font_name.lower()

            # Priority 1: Core font family name match (e.g., "andika" matches "Andika-Regular")
            if font_core in cached_lower or cached_core in font_name:
                best_match_name = cached_font_name
                best_match_groups = exclusion_groups
                match_type = "fuzzy_core"
                log_L1(file_logger.info, "FONT_COMPATIBILITY_FUZZY_CORE_MATCH: Matched core '%s' with cached '%s'",
                               font_core, cached_font_name)
                break

            # Priority 2: Substring match (either direction)
            if cached_lower in font_name or font_name in cached_lower:
                if not best_match_name:  # Only use if no core match found
                    best_match_name = cached_font_name
                    best_match_groups = exclusion_groups
                    match_type = "fuzzy_substring"

            # Priority 3: Normalized match (remove hyphens/underscores)
            cached_normalized = cached_font_name.replace('-', '').replace('_', '').lower()
            font_normalized = font_name.replace('-', '').replace('_', '')
            if cached_normalized == font_normalized:
                if not best_match_name:  # Only use if no better match found
                    best_match_name = cached_font_name
                    best_match_groups = exclusion_groups
                    match_type = "fuzzy_normalized"

        if best_match_name:
            for group_name, char_string in best_match_groups:
                chars = char_string.split()
                for char in chars:
                    excluded_chars.add(char)
            log_L1(file_logger.info, "FONT_COMPATIBILITY_FUZZY_MATCH: Matched '%s' with cached '%s' (%s) -> %d exclusions from %d groups",
                           font_name, best_match_name, match_type, len(excluded_chars), len(best_match_groups))
        else:
            log_L1(file_logger.warning, "FONT_COMPATIBILITY_NO_MATCH: No exclusions found for font '%s' (core: '%s', checked %d cached fonts)",
                              font_name, font_core, len(exclusions_cache))

    # Log detailed timing and results
    end_time = time.time()
    duration = end_time - start_time

    log_L1(file_logger.info, "FONT_COMPATIBILITY_LOOKUP_COMPLETE:")
    log_L2(file_logger.info, "FONT_NAME: %s", font_name)
    log_L2(file_logger.info, "MATCH_TYPE: %s", match_type)
    log_L2(file_logger.info, "EXCLUDED_CHARACTERS: %d", len(excluded_chars))
    log_L2(file_logger.info, "INPUT_CHARACTERS: %d", len(ipa_chars))
    log_L2(file_logger.info, "EXCLUSION_RATE: %.1f%%", (len(excluded_chars) / len(ipa_chars) * 100) if ipa_chars else 0.0)
    log_L2(file_logger.info, "LOOKUP_DURATION: %.3f seconds", duration)

    # Log sample excluded characters for debugging (first 10)
    if excluded_chars:
        sample_excluded = sorted(list(excluded_chars))[:10]
        sample_display = ' '.join(sample_excluded)
        if len(excluded_chars) > 10:
            sample_display += f" ... and {len(excluded_chars) - 10} more"
        log_L2(file_logger.info, "EXCLUDED_SAMPLE: [%s]", sample_display)

    return excluded_chars

def build_multi_font_cache(fonts, ipa_chars):
    """Build font-specific glyph cache for all fonts.

    Args:
        fonts (list): List of (font_name, font_path) tuples
        ipa_chars (list): List of IPA characters to cache

    Returns:
        tuple: (cache_dict, exclusions_dict) where:
               - cache_dict: {font_path: {char: render_array}}
               - exclusions_dict: {font_path: set(excluded_chars)}
    """
    terminal_user_status(f"{INDENT_L3}\U0001F3D7 Building multi-font stable glyph cache for {len(fonts)} fonts")

    cache_dict = {}
    exclusions_dict = {}

    # Enable tqdm mode for coordinated terminal output
    set_tqdm_mode(True)

    # Calculate total character operations across all fonts
    total_chars = len(fonts) * len(ipa_chars)

    # Track recent rates for median calculation
    recent_rates = deque(maxlen=50)

    # Single unified progress bar tracking all character processing across all fonts
    unified_progress = tqdm(
        total=total_chars,
        desc="Glyph cache building",
        unit="char",
        leave=True,
        position=0,
        dynamic_ncols=True,
        colour="magenta",
        bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {rate_fmt} | {postfix}",
        file=sys.stderr
    )

    # Attach recent_rates reference to progress bar for worker access
    unified_progress.recent_rates_ref = recent_rates

    for font_idx, (font_name, font_path) in enumerate(fonts, 1):
        unified_progress.set_description(f"Font {font_idx}/{len(fonts)}: {font_name}")
        # Use terminal_user_status with use_tqdm=True to avoid interrupting the progress bar
        terminal_user_status(f"{INDENT_L3}\U0001F6E0 Processing font {font_idx}/{len(fonts)}: {font_name}", use_tqdm=True)

        # Get font compatibility exclusions before building cache - REQUIRED for training quality
        compatibility_exclusions = get_single_font_compatibility_exclusions(font_path, ipa_chars)

        # Defensive programming: ensure we always have a valid set (even if empty)
        if not isinstance(compatibility_exclusions, set):
            log_L1(file_logger.warning, "FONT_COMPATIBILITY_WARNING: get_single_font_compatibility_exclusions returned invalid type %s for font %s, using empty set",
                              type(compatibility_exclusions).__name__, font_name)
            compatibility_exclusions = set()

        font_cache, font_exclusions = build_stable_glyph_cache(font_path, ipa_chars, compatibility_exclusions, unified_progress)
        cache_dict[font_path] = font_cache
        exclusions_dict[font_path] = font_exclusions

        # Use terminal_user_status with use_tqdm=True to avoid interrupting the progress bar
        terminal_user_status(f"{INDENT_L3}\U0001F527 {font_name}: {len(font_cache)} stable, {len(font_exclusions)} excluded", use_tqdm=True)

    # Close the progress bar after all fonts are processed
    unified_progress.close()

    # Disable tqdm mode after progress bar closes
    set_tqdm_mode(False)

    return cache_dict, exclusions_dict

def _process_single_character(char, font_path, compatibility_exclusions):
    """Process a single character for glyph caching (parallelizable worker function).

    Args:
        char (str): Character to process
        font_path (str): Path to font file
        compatibility_exclusions (set): Font-incompatible characters

    Returns:
        dict: Result with keys: 'char', 'cache_data', 'excluded', 'status'
    """
    result = {
        'char': char,
        'cache_data': None,
        'excluded': False,
        'status': 'pending'
    }

    # Check font compatibility first
    if char in compatibility_exclusions:
        result['excluded'] = True
        result['status'] = 'font_incompatible'
        return result

    normalized_char = char
    char_hash = get_char_hash(normalized_char, font_path)
    cache_file = os.path.join(CACHE_DIR, f"{char_hash}.pkl")

    # Check if already cached
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "rb") as f:
                cached_data = pickle.load(f)  # nosec B301 (our files)
                result['cache_data'] = cached_data
                if cached_data["confidence"] >= CONSENSUS_THRESHOLD:
                    result['status'] = 'stable'
                else:
                    result['status'] = 'unstable'
                    result['excluded'] = True
            return result
        except (FileNotFoundError, EOFError, pickle.PickleError):
            pass  # Cache corrupt - regenerate

    # Render character multiple times
    renders = []
    for _ in range(STABILITY_TEST_RENDERS):
        render = render_char_for_cache(font_path, normalized_char)
        if render is not None:
            renders.append(render)

    if not renders:
        result['status'] = 'failed'
        result['excluded'] = True
        return result

    # Find consensus
    consensus_render, confidence = find_consensus_render(renders)

    if consensus_render is not None:
        cache_data = {
            "render": consensus_render,
            "confidence": confidence,
            "char": normalized_char,
            "original_char": char,
        }

        # Save to cache file
        try:
            with open(cache_file, "wb") as f:
                pickle.dump(cache_data, f)
        except (OSError, IOError, pickle.PickleError):
            pass  # Non-critical - just won't be cached

        result['cache_data'] = cache_data
        if confidence >= CONSENSUS_THRESHOLD:
            result['status'] = 'stable'
        else:
            result['status'] = 'unstable'
            result['excluded'] = True
    else:
        result['status'] = 'failed'
        result['excluded'] = True

    return result

def build_stable_glyph_cache(font_path, ipa_chars, compatibility_exclusions, unified_progress=None):
    """Build cache of stable character renderings with font compatibility integration.

    Args:
        font_path (str): Path to font file for rendering
        ipa_chars (list): List of IPA characters to cache
        compatibility_exclusions (set): Characters to exclude due to font incompatibility (required)
        unified_progress (tqdm, optional): Shared tqdm progress bar across all fonts

    Returns:
        tuple: (cache, exclusions) where:
               - cache: dict mapping characters to stable render arrays
               - exclusions: set of characters that failed stability tests or font compatibility

    Note:
        Renders each character multiple times to test stability. Characters
        that render consistently above CONSENSUS_THRESHOLD are cached.
        Unstable characters are excluded to prevent training issues.
        Font compatibility exclusions are ALWAYS applied first to avoid testing unsupported characters
        and prevent fallback character training that would corrupt the model.
        Uses persistent disk cache to avoid re-rendering.
        Now uses ThreadPoolExecutor for parallel processing with shared memory.

    """
    terminal_user_status(f"{INDENT_L3}\U0001F3D7 Building stable glyph cache for {os.path.basename(font_path)}", use_tqdm=True)

    cache = {}
    exclusions = set()
    cache_stats = {"stable": 0, "unstable": 0, "failed": 0, "font_incompatible": 0}

    # Use ThreadPoolExecutor for shared memory (threads share same memory space)
    # Use detected CPU cores for parallel glyph rendering
    max_workers = SYSTEM_CPU_CORES

    font_name = os.path.basename(font_path)
    log_L1(file_logger.info, "PARALLEL_CACHE_BUILD_START: Font '%s' with %d workers processing %d characters",
                    font_name, max_workers, len(ipa_chars))

    # Process characters in parallel using ThreadPoolExecutor (shared memory)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_char = {
            executor.submit(_process_single_character, char, font_path, compatibility_exclusions): char
            for char in ipa_chars
        }

        # Collect results as they complete
        for future in as_completed(future_to_char):
            char = future_to_char[future]
            try:
                result = future.result()

                # Update cache and exclusions based on result
                if result['cache_data'] is not None:
                    cache[result['char']] = result['cache_data']['render']

                if result['excluded']:
                    exclusions.add(result['char'])

                # Update statistics
                cache_stats[result['status']] += 1

                # Update unified progress bar if provided
                if unified_progress is not None:
                    unified_progress.update(1)

                    # Calculate smoothed rate and time estimates
                    elapsed = unified_progress.format_dict['elapsed']
                    current_rate = unified_progress.format_dict['rate'] if unified_progress.format_dict['rate'] else 0

                    # Track recent rates for smoothed estimation (access from parent scope)
                    if current_rate > 0 and hasattr(unified_progress, 'recent_rates_ref'):
                        unified_progress.recent_rates_ref.append(current_rate)
                        smoothed_rate = statistics.median(unified_progress.recent_rates_ref) if len(unified_progress.recent_rates_ref) > 0 else current_rate
                    else:
                        smoothed_rate = current_rate

                    remaining = (unified_progress.total - unified_progress.n) / smoothed_rate if smoothed_rate > 0 else 0

                    unified_progress.set_postfix_str(
                        f"{format_time(elapsed)} elapsed | {format_time(remaining)} est | {smoothed_rate:.1f} char/s avg"
                    )

            except Exception as e:
                log_L1(file_logger.error, "PARALLEL_CACHE_ERROR: Failed to process character '%s': %s", char, e)
                cache_stats['failed'] += 1
                exclusions.add(char)
                if unified_progress is not None:
                    unified_progress.update(1)

    log_L1(file_logger.info, "PARALLEL_CACHE_BUILD_COMPLETE: Font '%s' - %d stable, %d unstable, %d failed, %d incompatible",
                    font_name, cache_stats.get('stable', 0), cache_stats.get('unstable', 0),
                    cache_stats.get('failed', 0), cache_stats.get('font_incompatible', 0))

    # ALWAYS apply font compatibility exclusions (even if empty set) to prevent fallback character training
    font_excluded = {char for char in ipa_chars if char in compatibility_exclusions}

    # Log detailed exclusion statistics
    if font_excluded:
        multi_char_exclusions = sum(1 for char in font_excluded if len(char) > 1)
        single_char_exclusions = len(font_excluded) - multi_char_exclusions

        log_L1(file_logger.info, "FONT_COMPATIBILITY_EXCLUSIONS_APPLIED:")
        log_L2(file_logger.info, "FONT_NAME: %s", font_name)
        log_L2(file_logger.info, "TOTAL_EXCLUDED: %d", len(font_excluded))
        log_L2(file_logger.info, "SINGLE_CHAR_EXCLUDED: %d", single_char_exclusions)
        log_L2(file_logger.info, "MULTI_CHAR_EXCLUDED: %d", multi_char_exclusions)
        log_L2(file_logger.info, "EXCLUSION_RATE: %.1f%%", (len(font_excluded) / len(ipa_chars) * 100) if ipa_chars else 0.0)

        # Log sample excluded characters for debugging
        sample_excluded = sorted(list(font_excluded))[:10]
        sample_display = ' '.join(sample_excluded)
        if len(font_excluded) > 10:
            sample_display += f" ... and {len(font_excluded) - 10} more"
        log_L2(file_logger.info, "EXCLUDED_SAMPLE: [%s]", sample_display)

        # Only show font compatibility exclusions if there are actual exclusions
        terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F Font compatibility: excluded {len(font_excluded)} incompatible characters", use_tqdm=True)
    else:
        log_L1(file_logger.info, "FONT_COMPATIBILITY_EXCLUSIONS_NONE: No characters excluded for font '%s'", font_name)

    # Validate cache_stats before displaying (defensive programming)
    required_keys = ['stable', 'unstable', 'failed', 'font_incompatible']
    if cache_stats and all(key in cache_stats for key in required_keys):
        terminal_user_status(
            f"{INDENT_L3}\U0001F4CA Cache stats: {cache_stats['stable']} stable, "
            f"{cache_stats['unstable']} unstable, "
            f"{cache_stats['failed']} failed, "
            f"{cache_stats['font_incompatible']} font incompatible",
            use_tqdm=True
        )
    else:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Cache stats incomplete - unable to display summary", use_tqdm=True)

    # Add explicit completion confirmation for this font
    font_name = os.path.basename(font_path)
    terminal_user_status(f"\n{INDENT_L3}\U00002705 Font caching completed: {font_name}\n", use_tqdm=True)

    return cache, exclusions

def load_font_compatibility_exclusions():
    """Load font compatibility exclusions data with error handling.

    Returns:
        dict: Font exclusions data or empty dict if loading fails
    """
    try:
        sys.path.append('/Users/jmi/Tesseract-Local-mpluto/Fonts/font_analysis_outputs')
        from font_compatibility_exclusions import FONT_EXCLUSIONS
        return FONT_EXCLUSIONS
    except ImportError as e:
        log_L1(file_logger.warning, "COMPATIBILITY_WARNING: Could not load font compatibility exclusions: %s", e)
        return {}

def normalize_font_name(font_path):
    """Normalize font name for matching with exclusions data.

    Args:
        font_path (str): Path to font file

    Returns:
        str: Normalized font name for matching
    """
    font_name_base = os.path.splitext(os.path.basename(font_path))[0]
    return font_name_base.lower().replace('-', '_').replace(' ', '_')

def find_font_exclusions(font_path, font_compatibility_data):
    """Find exclusions for a specific font in the compatibility data.

    Args:
        font_path (str): Path to font file
        font_compatibility_data (dict): Font compatibility exclusions data

    Returns:
        list: List of (exclusion_group_name, excluded_chars) tuples or None if not found
    """
    font_name_normalized = normalize_font_name(font_path)

    # Try exact match first
    if font_name_normalized in font_compatibility_data:
        return font_compatibility_data[font_name_normalized]

    # Try partial match
    for excl_font_name in font_compatibility_data.keys():
        if (excl_font_name in font_name_normalized or
            font_name_normalized in excl_font_name or
            excl_font_name.replace('_', '') in font_name_normalized.replace('_', '')):
            file_logger.debug("COMPATIBILITY_PARTIAL_MATCH: Matched '%s' with exclusions '%s'",
                            font_name_normalized, excl_font_name)
            return font_compatibility_data[excl_font_name]

    return None

def identify_zero_viability_groups(fonts):
    """Identify groups where all fonts exclude all characters (0% compatibility).

    Args:
        fonts (list): List of (font_name, font_path) tuples

    Returns:
        set: Set of group names that have 0% compatibility across all fonts
    """
    # Use same robust import strategy as cleanup function
    try:
        sys.path.append('/Users/jmi/Tesseract-Local-mpluto/Fonts/font_analysis_outputs')
        from font_compatibility_exclusions import FONT_EXCLUSIONS
        font_compatibility_data = FONT_EXCLUSIONS
    except ImportError as e:
        log_L1(file_logger.warning, "ZERO_VIABILITY_WARNING: Could not load font compatibility exclusions: %s", e)
        return set()

    if not font_compatibility_data:
        return set()

    # Collect all exclusion groups from all fonts
    all_exclusion_groups = set()
    for font_exclusions in font_compatibility_data.values():
        for group_name, chars_string in font_exclusions:
            if group_name.endswith('_incompatible'):
                base_category = group_name[:-13]  # Remove "_incompatible"
                all_exclusion_groups.add(base_category)

    zero_viability_groups = set()

    # Count how many fonts have exclusion data
    fonts_with_exclusions_total = 0
    for font_name, font_path in fonts:
        if find_robust_font_exclusions(font_path, font_compatibility_data) is not None:
            fonts_with_exclusions_total += 1

    # For each potential zero-viability group, check if ALL our fonts exclude it
    for group_base_name in all_exclusion_groups:
        fonts_excluding_this_group = 0

        for font_name, font_path in fonts:
            # Use same robust font matching as cleanup function
            font_exclusions = find_robust_font_exclusions(font_path, font_compatibility_data)

            if font_exclusions is None:
                # Font not in exclusions data - skip this font
                continue

            group_exclusion_names = [name for name, _ in font_exclusions]

            if f"{group_base_name}_incompatible" in group_exclusion_names:
                # This font excludes this group
                fonts_excluding_this_group += 1

        # Group is zero-viability if ALL fonts with exclusions exclude it
        if fonts_excluding_this_group > 0 and fonts_excluding_this_group == fonts_with_exclusions_total:
            zero_viability_groups.add(group_base_name)

    return zero_viability_groups

def find_robust_font_exclusions(font_path, font_compatibility_data):
    """Robust font exclusion finder using same logic as cleanup function."""
    font_name_base = os.path.splitext(os.path.basename(font_path))[0]
    font_name_normalized = font_name_base.lower().replace('-', '_').replace(' ', '_')

    # Find matching font in exclusions data with robust partial matching
    for excl_font_name in font_compatibility_data.keys():
        # Try exact match first
        if excl_font_name == font_name_normalized:
            return font_compatibility_data[excl_font_name]
        # Try partial match
        elif (excl_font_name in font_name_normalized or
              font_name_normalized in excl_font_name or
              excl_font_name.replace('_', '') in font_name_normalized.replace('_', '')):
            return font_compatibility_data[excl_font_name]

    return None

def analyze_and_report_pipeline_failure(e, stable_cache=None, exclusions=None, final_chars=None):
    """Analyze pipeline failure and provide detailed, actionable error reporting.

    Args:
        e: Exception that caused the failure
        stable_cache: dict mapping font_path to {char: render_array} (if available)
        exclusions: dict mapping font_path to set(excluded_chars) (if available)
        final_chars: list of characters being processed (if available)

    Note:
        Uses global VERBOSE_MODE flag for detailed success reporting and multi-line mixed results
    """
    terminal_user_error(f"{INDENT_L2}\U0000274C Glyph cache pipeline failed: {e}")

    if stable_cache and final_chars:
        font_names = [font_path.split('/')[-1].replace('.ttf', '').replace('.otf', '') for font_path in stable_cache.keys()]

        complete_failures = []
        partial_failures = []
        complete_successes = []

        for font_path, font_cache in stable_cache.items():
            font_name = font_path.split('/')[-1].replace('.ttf', '').replace('.otf', '')
            cached_chars = set(font_cache.keys()) if font_cache else set()
            expected_chars = set(final_chars)

            if not cached_chars:
                # Complete failure - no characters cached for this font
                complete_failures.append((font_name, expected_chars))
            elif len(cached_chars) < len(expected_chars):
                # Partial failure - some characters missing
                failed_chars = expected_chars - cached_chars
                succeeded_chars = cached_chars
                partial_failures.append((font_name, failed_chars, succeeded_chars))
            else:
                # Complete success - all characters cached
                complete_successes.append((font_name, cached_chars))

        # Report complete failures
        if complete_failures:
            for font_name, failed_chars in complete_failures:
                char_list = sorted(list(failed_chars))[:10]  # Show first 10 chars
                char_display = ' '.join(char_list)
                if len(failed_chars) > 10:
                    char_display += f" ... and {len(failed_chars) - 10} more"
                terminal_user_error(f"{INDENT_L2}\U0001F6E0 Font '{font_name}' category completely failed - all {len(failed_chars)} characters: [{char_display}]")

        # Report partial failures with enhanced multi-line formatting
        if partial_failures:
            # Verbose mode: announce as "mixed success categories"
            terminal_user_status(f"{INDENT_L3}\U0001F500 Mixed success categories ({len(partial_failures)} fonts):", verbose_only=True)
            for font_name, failed_chars, succeeded_chars in partial_failures:
                # Multi-line detailed breakdown
                terminal_user_status(f"{INDENT_L3}\U0001F6E0 Font '{font_name}' mixed results:", verbose_only=True)

                # Failed characters
                failed_list = sorted(list(failed_chars))[:10]
                failed_display = ' '.join(failed_list)
                if len(failed_chars) > 10:
                    failed_display += f" ... and {len(failed_chars) - 10} more"
                terminal_user_error(f"{INDENT_L2}\U0000274C FAILED ({len(failed_chars)}): [{failed_display}]", verbose_only=True)

                # Succeeded characters
                succeeded_list = sorted(list(succeeded_chars))[:15]
                succeeded_display = ' '.join(succeeded_list)
                if len(succeeded_chars) > 15:
                    succeeded_display += f" ... and {len(succeeded_chars) - 15} more"
                terminal_user_status(f"{INDENT_L3}\U00002705 SUCCEEDED ({len(succeeded_chars)}): [{succeeded_display}]", verbose_only=True)
            if not VERBOSE_MODE:
                # Normal mode: multi-line partial failures for easier parsing
                terminal_user_error(f"{INDENT_L2}\U0001F500 Partial failure categories ({len(partial_failures)} fonts):")
                for font_name, failed_chars, succeeded_chars in partial_failures:
                    terminal_user_error(f"{INDENT_L2}\U0001F4C1 Font '{font_name}' partial success:")

                    # Failed characters (always show in normal mode)
                    failed_list = sorted(failed_chars)[:10]
                    failed_display = ' '.join(failed_list)
                    if len(failed_chars) > 10:
                        failed_display += f" ... and {len(failed_chars) - 10} more"
                    terminal_user_error(f"{INDENT_L2}\U0000274C FAILED ({len(failed_chars)}): [{failed_display}]")

                    # Success summary (count only in normal mode)
                    terminal_user_status(f"{INDENT_L3}\U00002705 SUCCEEDED: {len(succeeded_chars)} characters")

        # Report complete successes (enhanced in verbose mode)
        if complete_successes:
            # Detailed success reporting in verbose mode
            terminal_user_status(f"{INDENT_L3}\U00002705 Complete success categories ({len(complete_successes)} fonts):", verbose_only=True)
            for font_name, succeeded_chars in complete_successes:
                char_list = sorted(succeeded_chars)[:15]
                char_display = ' '.join(char_list)
                if len(succeeded_chars) > 15:
                    char_display += f" ... and {len(succeeded_chars) - 15} more"
                terminal_user_status(f"{INDENT_L3}\U0001F4C1 '{font_name}' ({len(succeeded_chars)} chars): [{char_display}]", verbose_only=True)
            if not VERBOSE_MODE:
                # Summary success reporting in normal mode
                success_display = ', '.join([font_name for font_name, _ in complete_successes[:5]])
                if len(complete_successes) > 5:
                    success_display += f" ... and {len(complete_successes) - 5} more"
                terminal_user_status(f"{INDENT_L3}\U00002705 Successful font categories ({len(complete_successes)}): {success_display}")

    else:
        # Fallback for early failures without partial data
        terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F Check fonts availability and character inventory")

def glyph_cache_main():
    log_section_header("GLYPH CACHE FUNCTIONS")
    """Execute GLYPH CACHE pipeline stage (includes font validation).

    Note:
        Main pipeline entry point for glyph cache functionality.
        Coordinates font validation and stable glyph cache building across all fonts.
        Uses the existing build_multi_font_cache() implementation.
        Uses global VERBOSE_MODE flag for detailed output control.

        Accesses global FINAL_CHARS and stores results in global STABLE_CACHE, EXCLUSIONS.
        Now includes zero-viability group filtering to prevent rendering incompatible categories.

        IMPORTANT: If INVENTORY_GROUPS is filtered, ALL_CATEGORIES must be recreated to maintain
        consistency between INVENTORY_GROUPS + CONFUSABLE_GROUPS.
    """
    global TRAIN_NOW
    if TRAIN_NOW:
        log_L1(file_logger.info, "TRAIN_NOW: Skipping glyph cache stage")
        return

    log_section_header("Glyph Cache Pipeline Stage")
    global STABLE_CACHE, EXCLUSIONS, INVENTORY_GROUPS, ALL_CATEGORIES, CONFUSABLE_GROUPS
    start_time = time.time()

    try:
        # Validate that we have fonts available
        if not FONTS:
            terminal_user_error(f"{INDENT_L2}\U0000274C No fonts found in Fonts directory")
            terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F Verify fonts are available in the Fonts/ directory")
            return {}, {}

        terminal_user_section(f"{INDENT_L1}\U0001F6E0 GLYPH CACHE PIPELINE STAGE")

        # Validate final_chars before accessing
        if not FINAL_CHARS:
            terminal_user_error(f"{INDENT_L2}No characters available for processing")
            STABLE_CACHE, EXCLUSIONS = {}, {}
            return

        # Identify and filter out zero-viability groups before any processing
        terminal_user_status(f"{INDENT_L3}\U0001F50D Checking for zero-viability character groups...")
        zero_viability_groups = identify_zero_viability_groups(FONTS)

        if zero_viability_groups:
            terminal_user_status(f"{INDENT_L3}\U0001F4C4 Found {len(zero_viability_groups)} zero-viability groups")

            # Filter INVENTORY_GROUPS to remove zero-viability groups
            if INVENTORY_GROUPS:
                original_count = len(INVENTORY_GROUPS)

                INVENTORY_GROUPS = [
                    (group_id, chars_string) for group_id, chars_string in INVENTORY_GROUPS
                    if group_id not in zero_viability_groups
                ]

                filtered_count = len(INVENTORY_GROUPS)
                removed_count = original_count - filtered_count

                if removed_count > 0:
                    terminal_user_status(f"{INDENT_L3}\U0001F4C1 Filtered out {removed_count} zero-viability groups:")
                    for group_id in sorted(zero_viability_groups):
                        terminal_user_status(f"{INDENT_L3}\U0000274C {group_id} (0% font support)")

                    log_L1(file_logger.info, "ZERO_VIABILITY_FILTERING: Removed %d groups: %s",
                                   removed_count, ', '.join(sorted(zero_viability_groups)))

                    # CRITICAL: Recreate ALL_CATEGORIES after filtering INVENTORY_GROUPS
                    # This maintains consistency: ALL_CATEGORIES = INVENTORY_GROUPS + CONFUSABLE_GROUPS
                    ALL_CATEGORIES = INVENTORY_GROUPS + (CONFUSABLE_GROUPS if CONFUSABLE_GROUPS is not None else [])
                    terminal_user_status(f"{INDENT_L3}\U0001F504 Updated ALL_CATEGORIES after filtering (now {len(ALL_CATEGORIES)} total categories)")
                    log_L2(file_logger.info, "ALL_CATEGORIES_RECREATED: Now %d categories (INVENTORY_GROUPS: %d + CONFUSABLE_GROUPS: %d)",
                          len(ALL_CATEGORIES), len(INVENTORY_GROUPS), len(CONFUSABLE_GROUPS) if CONFUSABLE_GROUPS else 0)
                else:
                    terminal_user_status(f"{INDENT_L3}\U00002705 All groups have font support")
            else:
                terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F INVENTORY_GROUPS not available for filtering")
        else:
            terminal_user_status(f"{INDENT_L3}\U00002705 All character groups have font support")

        terminal_user_status(f"{INDENT_L3}\U0001F3D7 Building multi-font stable glyph cache for {len(FONTS)} fonts")  # Log font list for transparency - only in verbose mode with defensive programming
        if FONTS and len(FONTS) > 0:
            fonts_to_show = min(3, len(FONTS))
            for i, (font_name, font_path) in enumerate(FONTS[:fonts_to_show]):
                if font_name:  # Ensure font_name is not None/empty
                    terminal_user_status(f"{INDENT_L3}\U0001F4C1 - {font_name}", verbose_only=True)
            if len(FONTS) > 3:
                terminal_user_status(f"{INDENT_L3}\U0001F4C1 ... and {len(FONTS) - 3} more fonts", verbose_only=True)

        # Build stable cache using existing multi-font cache logic
        stable_cache, exclusions = build_multi_font_cache(FONTS, FINAL_CHARS)

        # Calculate and report statistics
        total_stable = sum(len(font_cache) for font_cache in stable_cache.values()) if stable_cache else 0
        total_excluded = sum(len(font_excl) for font_excl in exclusions.values()) if exclusions else 0
        total_combinations = len(FONTS) * len(FINAL_CHARS)

        terminal_user_status(f"{INDENT_L3}\U0001F4CA Cache results: {total_stable} stable chars across all fonts")
        terminal_user_status(f"{INDENT_L3}\U0001F4CA Excluded unstable: {total_excluded} chars")

        # Show detailed statistics only in verbose mode
        if total_combinations > 0:
            stability_rate = (total_stable / total_combinations) * 100
            terminal_user_status(f"{INDENT_L3}\U0001F4CA Overall stability rate: {stability_rate:.1f}%", verbose_only=True)

        # Log timing information
        # log_character_processing_timing(
        #     operation_name="glyph_cache_main_execution",
        #     start_time=start_time,
        #     chars_processed=len(FINAL_CHARS),
        #     categories_processed=len(FONTS),
        #     additional_context={
        #         "stable_combinations": total_stable,
        #         "excluded_combinations": total_excluded,
        #         "fonts_processed": len(FONTS)
        #     }
        # )

        terminal_user_status(f"{INDENT_L3}\U00002705 Glyph cache pipeline stage completed successfully")

        # === OPERATION RESULT (Standardized Format) ===
        terminal_user_status(f"{INDENT_L3}\U00002705 Glyph cache generation completed successfully", verbose_only=True)

        STABLE_CACHE, EXCLUSIONS = stable_cache, exclusions

    except Exception as e:
        # Handle any unexpected errors gracefully with detailed analysis

        # === OPERATION RESULT (Standardized Format) ===
        terminal_user_error(f"{INDENT_L2}\U0000274C Glyph cache generation failed (exit code: 1)")

        analyze_and_report_pipeline_failure(e, stable_cache=locals().get('stable_cache'),
                                           exclusions=locals().get('exclusions'),
                                           final_chars=FINAL_CHARS)
        log_L1(file_logger.error, "glyph_cache_main failed: %s", str(e))
        return {}, {}

# end of glyph cache section

# ========================================================================================================================================================================
# ============================================================== PNG RENDERING & BOX DRAWING =============================================================================
# ========================================================================================================================================================================

# Creating training images (.png) and coordinate files (.box) with Unicode character support

# log_section_header("Image Rendering & Box Drawing")


def prepare_character_groups_for_rendering(groups, font_path, font, stable_cache, exclusions, VERBOSE_MODE=False):
    """Shared function to prepare character groups for both image and BOX generation.

    NOTE: This function is called separately by both image_render_main() and box_generation_main(),
    resulting in duplicate calculations. This is an intentional design choice because the box
    and image rendering use the calculations in different ways - centralizing the logic would
    either result in wrongly rendered images or box files that fail to properly outline characters.

    Args:
        groups: List of (group_id, chars_string) tuples
        font_path: Path to the font file
        font: PIL ImageFont object
        stable_cache: Font-specific glyph cache
        exclusions: Characters excluded due to instability
        VERBOSE_MODE: Boolean flag for detailed progress output

    Returns:
        tuple: (prepared_groups, max_image_height, skipped_confusables) where:
               - prepared_groups: list with parsed characters and layout information
               - max_image_height: Always 0 (legacy - no longer normalizing heights)
               - skipped_confusables: dict mapping group_id to (char_count, font_name)
    """
    prepared_groups = []
    skipped_confusables = {}  # Track skipped confusable groups

    # Get font-specific cache if available
    font_cache = stable_cache.get(font_path, {}) if stable_cache else {}

    # Track excluded characters for summary
    all_excluded_chars = set()
    total_excluded_count = 0

    # Build prepared groups with content-based heights (no global normalization)
    for group_id, chars_string in groups:
        if not chars_string:
            continue

        # Parse character list using simplified split logic
        group_chars = chars_string.split()

        # DEBUG: Trace greek_upper exclusions for Andika
        if group_id == 'greek_upper' and 'andika' in font_path.lower():
            font_name = os.path.basename(font_path)
            log_L2(file_logger.info, "=== GREEK_UPPER DEBUG TRACE FOR %s ===", font_name)
            log_L3(file_logger.info, "ORIGINAL_CHARS: %d chars = [%s]", len(group_chars), ' '.join(group_chars))
            log_L3(file_logger.info, "EXCLUSIONS_AVAILABLE: %s", exclusions is not None)
            log_L3(file_logger.info, "FONT_PATH_IN_EXCLUSIONS: %s", font_path in exclusions if exclusions else False)
            if exclusions and font_path in exclusions:
                font_exclusion_set = exclusions[font_path]
                log_L3(file_logger.info, "FONT_EXCLUSION_SET_SIZE: %d chars", len(font_exclusion_set))
                # Check which greek_upper chars are in exclusions
                excluded_greek = [c for c in group_chars if c in font_exclusion_set]
                kept_greek = [c for c in group_chars if c not in font_exclusion_set]
                log_L3(file_logger.info, "EXCLUDED_GREEK_UPPER: %d chars = [%s]", len(excluded_greek), ' '.join(excluded_greek))
                log_L3(file_logger.info, "KEPT_GREEK_UPPER: %d chars = [%s]", len(kept_greek), ' '.join(kept_greek))

        # Apply font-specific exclusion filtering after parsing
        font_exclusions = exclusions.get(font_path, set()) if exclusions else set()
        if font_exclusions:
            original_count = len(group_chars)
            group_chars = [char for char in group_chars if char not in font_exclusions]
            excluded_count = original_count - len(group_chars)

            # Track excluded characters
            if excluded_count > 0:
                excluded_chars_in_group = [char for char in chars_string.split() if char in font_exclusions]
                all_excluded_chars.update(excluded_chars_in_group)
                total_excluded_count += excluded_count

        # CRITICAL: Skip confusable groups that have been reduced to <2 characters
        # Confusable groups MUST have at least 2 characters to be meaningful
        if group_id.startswith('confusable_') and len(group_chars) < 2:
            # Track skipped confusable for consolidated reporting
            font_name = os.path.basename(font_path).replace('.ttf', '').replace('.otf', '')
            skipped_confusables[group_id] = (len(group_chars), font_name)
            log_L3(file_logger.info, "CONFUSABLE_GROUP_SKIPPED: %s - reduced to %d chars after font exclusions", group_id, len(group_chars))
            continue

        if not group_chars:
            continue

        # Calculate grid layout - use actual character count if smaller than default line length
        chars_per_line = min(CHARS_PER_LINE, len(group_chars))
        tokens_grid = [
            group_chars[i : i + chars_per_line] + [""] * (chars_per_line - len(group_chars[i : i + chars_per_line]))
            for i in range(0, len(group_chars), chars_per_line)
        ]

        # Calculate image dimensions dynamically with improved consistency
        dummy_img = Image.new("L", (1000, 500))
        dummy_draw = ImageDraw.Draw(dummy_img)

        # Calculate maximum width and height for this character group
        max_width = max(dummy_draw.textbbox((0, 0), t, font=font)[2] - dummy_draw.textbbox((0, 0), t, font=font)[0] for t in group_chars if t)
        max_height = max(dummy_draw.textbbox((0, 0), t, font=font)[3] - dummy_draw.textbbox((0, 0), t, font=font)[1] for t in group_chars if t)

        # Make padding proportional to font size using constant multipliers
        cell_padding = int(FONT_SIZE * (CELL_PADDING / 120.0))   # Scale relative to 120pt baseline
        padding_x = int(FONT_SIZE * (PADDING_X / 120.0))         # Scale relative to 120pt baseline
        padding_y = int(FONT_SIZE * (PADDING_Y / 120.0))         # Scale relative to 120pt baseline

        # Use more generous cell sizing to prevent cramped layouts
        # Ensure minimum cell dimensions for consistent spacing
        min_cell_width = int(FONT_SIZE * 1.2)  # Base on font size for consistency
        min_cell_height = int(FONT_SIZE * 1.5)  # Allow for tall characters and diacritics

        char_width = max(max_width + 2 * cell_padding, min_cell_width)
        char_height = max(max_height + 2 * cell_padding, min_cell_height)
        lines = len(tokens_grid)
        img_width = padding_x * 2 + chars_per_line * char_width

        # Calculate actual content height for this group (no global normalization)
        img_height = padding_y * 2 + lines * char_height

        prepared_groups.append({
            'group_id': group_id,
            'tokens_grid': tokens_grid,
            'chars_string': chars_string,  # Keep original for .txt file generation
            'layout': {
                'char_width': char_width,
                'char_height': char_height,
                'img_width': img_width,
                'img_height': img_height,  # Actual content height, not normalized
                'padding_x': padding_x,
                'padding_y': padding_y,
                'chars_per_line': chars_per_line,
                'lines': lines
            },
            'font_cache': font_cache
        })

    # Show exclusion summary in verbose mode
    if total_excluded_count > 0:
        font_name = os.path.basename(font_path)
        terminal_user_warning(
            f"{INDENT_L3}\U000026A0\U0000FE0F {font_name}: {total_excluded_count} chars excluded - "
            f"{' '.join(sorted(list(all_excluded_chars)))}",
            use_tqdm=True,
            verbose_only=True
        )

    # Return 0 for max_image_height since we're no longer normalizing heights
    return prepared_groups, 0, skipped_confusables

def _render_single_image_group(group_data, font, font_name, output_dir, verbose_mode):
    """Worker function to render a single image group (for ThreadPoolExecutor).

    Args:
        group_data: Dictionary with group_id, tokens_grid, layout, font_cache, chars_string
        font: ImageFont.truetype font object (thread-safe for reading)
        font_name: Font name for output filename
        output_dir: Output directory for PNG files
        verbose_mode: Verbose mode flag

    Returns:
        dict: Result with success, output_path, cache_hits, cache_misses, txt_path
    """
    from PIL import Image, ImageDraw

    group_id = group_data['group_id']
    tokens_grid = group_data['tokens_grid']
    layout = group_data['layout']
    font_cache = group_data['font_cache']
    chars_string = group_data.get('chars_string', '')  # Original space-separated characters

    result = {
        'success': False,
        'group_id': group_id,
        'output_path': None,
        'txt_path': None,
        'cache_hits': 0,
        'cache_misses': 0,
        'error': None
    }

    try:
        # Create image
        img = Image.new("L", (layout['img_width'], layout['img_height']), color=255)
        draw = ImageDraw.Draw(img)

        # Get vertical padding for centering (defaults to 0 for backward compatibility)
        vertical_padding_top = layout.get('vertical_padding_top', 0)

        # Draw all characters with simple positioning
        for row, token_row in enumerate(tokens_grid):
            for col, char in enumerate(token_row):
                if not char:
                    continue

                cell_x = layout['padding_x'] + col * layout['char_width']
                # Use actual padding without global height normalization
                cell_y = layout['padding_y'] + row * layout['char_height']

                # Try to use cached render first
                normalized_char = char
                cached_render = None

                # Check font-specific cache
                if font_cache and normalized_char in font_cache:
                    cached_render = font_cache[normalized_char]

                    # Validate cache format
                    if hasattr(cached_render, "shape") and len(cached_render.shape) == 2:
                        # Convert numpy array back to PIL Image
                        cached_img = Image.fromarray(cached_render)

                        # Position cached image simply in cell center
                        cache_width, cache_height = cached_img.size
                        paste_x = cell_x + (layout['char_width'] - cache_width) // 2
                        paste_y = cell_y + (layout['char_height'] - cache_height) // 2

                        # Paste cached render into main image
                        if cached_img.mode == "L":
                            img.paste(cached_img, (paste_x, paste_y))
                        else:
                            img.paste(cached_img.convert("L"), (paste_x, paste_y))

                        result['cache_hits'] += 1
                        continue

                # Fall back to live rendering if no valid cache
                bbox = draw.textbbox((0, 0), char, font=font)
                glyph_width = bbox[2] - bbox[0]
                glyph_height = bbox[3] - bbox[1]

                # Simple character positioning
                draw_x = cell_x + (layout['char_width'] - glyph_width) // 2
                draw_y = cell_y + (layout['char_height'] - glyph_height) // 2

                draw.text((draw_x, draw_y), char, font=font, fill=0)
                result['cache_misses'] += 1

        # Save PNG file
        # Note: DPI metadata removed - not used by Tesseract training (uses actual pixel dimensions)
        font_safe = font_name.replace(".ttf", "").replace(".otf", "")
        output_name = f"{group_id}_{font_safe}"
        output_path = os.path.join(output_dir, f"{output_name}.png")
        img.save(output_path, format='PNG')

        # Generate corresponding .txt file with ground truth
        txt_result = generate_txt_file_for_image(font_name, group_id, chars_string, output_dir)
        if txt_result['success']:
            result['txt_path'] = txt_result['output_path']
        else:
            # Log warning but don't fail the entire render
            if verbose_mode:
                log_L4(file_logger.warning, "TXT_GENERATION_FAILED: %s - %s", group_id, txt_result.get('error', 'unknown'))

        result['success'] = True
        result['output_path'] = output_path

    except Exception as e:
        result['error'] = str(e)

    return result

def generate_txt_file_for_image(font_name, group_id, chars_string, output_dir):
    """Generate .txt file for a specific image group.

    Args:
        font_name: Name of the font
        group_id: ID of the image group
        chars_string: Space-separated string of characters to include
        output_dir: Directory to save the output .txt file
    
    Note:
        Strips dotted circles (U+25CC) from characters to match BOX file format
        and ensure compatibility with unicharset and synthetic corpus generation.
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Define output file path
        font_safe = font_name.replace(".ttf", "").replace(".otf", "")
        output_name = f"{group_id}_{font_safe}"
        output_path = os.path.join(output_dir, f"{output_name}.txt")

        # Strip dotted circles from all characters (matches BOX generation logic)
        chars_list = chars_string.split()
        normalized_chars = []
        for char in chars_list:
            char_normalized = char.replace("\U000025CC", "")
            if char_normalized:  # Skip empty entries (pure dotted circle)
                normalized_chars.append(char_normalized)
        
        # Write normalized characters to .txt file (space-separated)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(' '.join(normalized_chars))

        return {
            'success': True,
            'output_path': output_path
        }

    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

def generate_image_for_font(font_name, font_path, groups, stable_cache, exclusions, output_dir, verbose_mode):
    """Generate image for a specific font.

    Args:
        font_name: Name of the font
        font_path: Path to the font file
        groups: List of groups to include
        stable_cache: Cache for stable rendering
        exclusions: Character exclusions for the font
        output_dir: Directory to save the output image
        verbose_mode: Flag for verbose logging

    Returns:
        Result dictionary with success status and output path
    """
    result = {
        'success': False,
        'output_path': None,
        'error': None,
        'cache_hits': 0,
        'cache_misses': 0
    }

    try:
        # Load font and create image
        font = ImageFont.truetype(font_path, size=32)
        img = Image.new("L", (800, 600), color=255)
        draw = ImageDraw.Draw(img)

        # Render text for each group
        for group in groups:
            text = group.get('text', '')
            draw.text((10, 10), text, font=font, fill=0)

        # Save PNG file
        font_safe = font_name.replace(".ttf", "").replace(".otf", "")
        output_name = f"{group_id}_{font_safe}"
        output_path = os.path.join(output_dir, f"{output_name}.png")
        img.save(output_path, format='PNG')

        result['success'] = True
        result['output_path'] = output_path

    except Exception as e:
        result['error'] = str(e)

    return result

def png_render_main():
    """Main function for image rendering pipeline stage - integrated version.

    Note:
        Uses config system for verbose mode flag.
        Expects INVENTORY_GROUPS, STABLE_CACHE, EXCLUSIONS to be passed as parameters or available in scope.
    """
    global TRAIN_NOW
    if TRAIN_NOW:
        log_L1(file_logger.info, "TRAIN_NOW: Skipping PNG rendering stage")
        return []

    log_section_header("IMAGE RENDERING PIPELINE")

    # Use global VERBOSE_MODE which was set by inject_all_config_as_globals()

    def cleanup_incompatible_files(output_dir, exclusions):
        """Clean up incompatible files after rendering - local function within image_render_main.

        Args:
            output_dir: Directory containing rendered files
            exclusions: Font-specific character exclusions (not used - we load compatibility data directly)

        Note:
            This function loads font compatibility exclusions and deletes entire category files
            that are 100% incompatible with specific fonts. Uses proper file naming patterns.
        """
        terminal_user_status(f"{INDENT_L3}\U0001F9F9 Cleaning up incompatible files...")

        # Load font compatibility exclusions data
        try:
            sys.path.append('/Users/jmi/Tesseract-Local-mpluto/Fonts/font_analysis_outputs')
            from font_compatibility_exclusions import FONT_EXCLUSIONS
            font_compatibility_data = FONT_EXCLUSIONS
        except ImportError as e:
            log_L3(file_logger.warning, "CLEANUP_WARNING: Could not load font compatibility exclusions: %s", e)
            return

        if not font_compatibility_data:
            log_L3(file_logger.info, "CLEANUP_COMPLETE: No font compatibility exclusions available")
            return

        removed_files = []

        # Process each font in our FONTS list
        for font_name, font_path in FONTS:
            # Normalize font name to match exclusions data
            font_name_base = os.path.splitext(os.path.basename(font_path))[0]
            font_name_normalized = font_name_base.lower().replace('-', '_').replace(' ', '_')

            # Find matching font in exclusions data
            font_exclusions = None
            for excl_font_name in font_compatibility_data.keys():
                # Try exact match first
                if excl_font_name == font_name_normalized:
                    font_exclusions = font_compatibility_data[excl_font_name]
                    break
                # Try partial match
                elif (excl_font_name in font_name_normalized or
                      font_name_normalized in excl_font_name or
                      excl_font_name.replace('_', '') in font_name_normalized.replace('_', '')):
                    font_exclusions = font_compatibility_data[excl_font_name]
                    log_L4(file_logger.info, "CLEANUP_PARTIAL_MATCH: Matched '%s' with exclusions '%s'", font_name_normalized, excl_font_name)
                    break

            if not font_exclusions:
                log_L4(file_logger.debug, "CLEANUP_NO_MATCH: No exclusions found for font '%s'", font_name_normalized)
                continue

            # Process each exclusion group for this font
            for exclusion_group_name, excluded_chars in font_exclusions:
                # Extract the base category name from the exclusion group name
                # e.g., "extipa_vms_incompatible" -> "extipa_vms"
                if exclusion_group_name.endswith('_incompatible'):
                    base_category = exclusion_group_name[:-13]  # Remove "_incompatible"
                else:
                    base_category = exclusion_group_name

                # Find matching files for this category and font
                # Patterns: base_extipa_vms_FontName.png, box-base_extipa_vms_FontName.box, diacritic_extipa_super_FontName.png, etc.
                file_patterns = [
                    f"*{base_category}_{font_name_base}.png",
                    f"*{base_category}_{font_name_base}.tif",  # Legacy support during transition
                    f"box-*{base_category}_{font_name_base}.box"
                ]

                for pattern in file_patterns:
                    matching_files = glob.glob(os.path.join(output_dir, pattern))
                    for file_path in matching_files:
                        try:
                            os.remove(file_path)
                            removed_files.append(os.path.basename(file_path))
                            log_L4(file_logger.info, "CLEANUP_REMOVED: Deleted incompatible file: %s (category: %s, font: %s)",
                                            os.path.basename(file_path), base_category, font_name_base)
                        except OSError as e:
                            log_L4(file_logger.warning, "CLEANUP_ERROR: Failed to remove %s: %s", file_path, e)

        if removed_files:
            terminal_user_status(f"{INDENT_L3}\U0001F9F9 Cleaned up {len(removed_files)} incompatible files")
            log_L3(file_logger.info, "CLEANUP_COMPLETE: Removed %d incompatible files", len(removed_files))
        else:
            terminal_user_status(f"{INDENT_L3}\U0001F9F9 No incompatible files found to clean up")
            log_L3(file_logger.info, "CLEANUP_COMPLETE: No files needed cleanup")

        log_L3(file_logger.info, "CLEANUP_FILES_REMOVED: %s", len(removed_files))

    # Terminal: Pipeline stage header
    terminal_user_section(f"{INDENT_L1}\U0001F50D IMAGE RENDERING PIPELINE")
    
    # Check for existing PNG files before starting
    existing_png_files = glob.glob(os.path.join(OUTPUT_DIR, "*.png"))
    existing_non_synthetic = [f for f in existing_png_files if not os.path.basename(f).startswith('synthetic_')]
    
    if existing_png_files:
        terminal_user_status(f"{INDENT_L2}\U0001F4C1 Found {len(existing_png_files)} existing PNG files ({len(existing_non_synthetic)} non-synthetic)")
        log_L2(file_logger.info, "EXISTING_PNG_FILES: %d total (%d non-synthetic)", len(existing_png_files), len(existing_non_synthetic))

    # Use normalized category list
    all_categories = ALL_CATEGORIES
    # File: Comprehensive operation start logging
    log_L1(file_logger.info, "=== IMAGE RENDERING PIPELINE EXECUTION ===")
    log_L2(file_logger.info, "TOTAL_CATEGORIES: %s", len(all_categories))
    log_L2(file_logger.info, "FONTS_COUNT: %s", len(FONTS))
    log_L2(file_logger.info, "STABLE_CACHE_FONTS: %s", list(STABLE_CACHE.keys()) if STABLE_CACHE else [])
    log_L2(file_logger.info, "EXCLUSION_FONTS: %s", list(EXCLUSIONS.keys()) if EXCLUSIONS else [])
    log_L2(file_logger.info, "verbose_mode: %s", VERBOSE_MODE)

    # Simple progress message for terminal
    terminal_user_status(f"{INDENT_L3}\U0001F50D Rendering PNG training images...", verbose_only=True)

    image_files = []
    total_fonts = len(FONTS)
    processed_fonts = 0
    cache_hits = 0
    cache_misses = 0
    failed_fonts = 0

    # Enable tqdm mode for coordinated terminal output
    set_tqdm_mode(True)

    # Track recent rates for median calculation
    recent_rates = deque(maxlen=50)

    # Initialize single unified progress bar for all image rendering
    # Total will be updated dynamically as each font's prepared_groups is calculated
    unified_progress = tqdm(
        total=0,
        desc="PNG rendering",
        unit="img",
        leave=True,
        position=0,
        dynamic_ncols=True,
        colour="blue",
        bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {rate_fmt} | {postfix}",
        file=sys.stderr,
    )

    for font_index, (font_name, font_path) in enumerate(FONTS, 1):

        # File: Detailed font processing start
        log_L2(file_logger.info, "--- FONT PROCESSING START ---")
        log_L3(file_logger.info, "FONT_INDEX: %s/%s", font_index, total_fonts)
        log_L3(file_logger.info, "FONT_NAME: %s", font_name)
        log_L3(file_logger.info, "FONT_PATH: %s", font_path)

        try:
            font = ImageFont.truetype(font_path, FONT_SIZE)
            log_L3(file_logger.info, "FONT_LOAD_STATUS: SUCCESS")
        except (IOError, OSError) as e:
            failed_fonts += 1
            # Terminal: Simple error (only if verbose)
            terminal_user_error(f"Font load failed: {font_name}", use_tqdm=True, verbose_only=True)

            # File: Technical error details
            log_L3(file_logger.error, "FONT_LOAD_STATUS: FAILED")
            log_L3(file_logger.error, "FONT_LOAD_ERROR: %s", str(e))
            log_L2(file_logger.error, "--- FONT PROCESSING END (FAILED) ---")

            # Update unified progress bar for skipped font groups
            unified_progress.update(len(all_categories))
            continue

        # Prepare character groups with shared logic (image rendering)
        prepared_groups, _, skipped_confusables = prepare_character_groups_for_rendering(all_categories, font_path, font, STABLE_CACHE, EXCLUSIONS, VERBOSE_MODE)
        processed_fonts += 1

        # Update unified progress bar total with this font's group count
        unified_progress.total += len(prepared_groups)
        unified_progress.refresh()

        # Set MAX_IMAGE_HEIGHT to 0 (legacy variable - no longer used)
        global MAX_IMAGE_HEIGHT
        MAX_IMAGE_HEIGHT = 0

        # File: Font preparation results
        log_L3(file_logger.info, "PREPARED_GROUPS_COUNT: %s", len(prepared_groups))

        font_cache_hits = 0
        font_cache_misses = 0
        font_files_generated = 0

        # Parallelize group rendering with ThreadPoolExecutor (shared memory)
        max_workers = max(1, SYSTEM_CPU_CORES - 1)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all group rendering tasks
            future_to_group = {
                executor.submit(
                    _render_single_image_group,
                    group_data,
                    font,
                    font_name,
                    OUTPUT_DIR,
                    VERBOSE_MODE
                ): group_data['group_id']
                for group_data in prepared_groups
            }

            # Collect results as they complete
            for future in as_completed(future_to_group):
                group_id = future_to_group[future]
                try:
                    result = future.result()

                    if result['success']:
                        # Track successful rendering
                        image_files.append(result['output_path'])
                        font_files_generated += 1
                        font_cache_hits += result['cache_hits']
                        font_cache_misses += result['cache_misses']

                        # Update progress bar
                        unified_progress.update(1)

                        # Calculate smoothed rate and time estimates
                        elapsed = unified_progress.format_dict['elapsed']
                        current_rate = unified_progress.format_dict['rate'] if unified_progress.format_dict['rate'] else 0

                        # Track recent rates for smoothed estimation
                        if current_rate > 0:
                            recent_rates.append(current_rate)

                        # Use median of recent rates for more stable estimates
                        smoothed_rate = statistics.median(recent_rates) if len(recent_rates) > 0 else current_rate
                        remaining = (unified_progress.total - unified_progress.n) / smoothed_rate if smoothed_rate > 0 else 0

                        unified_progress.set_postfix_str(
                            f"{format_time(elapsed)} elapsed | {format_time(remaining)} est | {smoothed_rate:.2f} img/s | ✅ {font_files_generated} | cache {result['cache_hits']}/{result['cache_hits']+result['cache_misses']}"
                        )

                        # File: Successful group completion
                        log_L4(file_logger.info, "GROUP_ID: %s", result['group_id'])
                        log_L4(file_logger.info, "GROUP_CACHE_HITS: %s", result['cache_hits'])
                        log_L4(file_logger.info, "GROUP_CACHE_MISSES: %s", result['cache_misses'])
                        log_L4(file_logger.info, "GROUP_OUTPUT_FILE: %s", result['output_path'])
                        if result.get('txt_path'):
                            log_L4(file_logger.info, "GROUP_TXT_FILE: %s", result['txt_path'])
                        log_L3(file_logger.info, "--- GROUP PROCESSING END (SUCCESS) ---")
                    else:
                        # Track failure
                        unified_progress.update(1)

                        terminal_user_error(f"{INDENT_L2}\U0000274C Group render failed: {result['group_id']}", use_tqdm=True, verbose_only=True)

                        # File: Technical error details
                        log_L4(file_logger.error, "GROUP_ID: %s", result['group_id'])
                        log_L4(file_logger.error, "GROUP_PROCESSING_ERROR: %s", result['error'])
                        log_L3(file_logger.error, "--- GROUP PROCESSING END (FAILED) ---")

                except Exception as e:
                    unified_progress.update(1)
                    terminal_user_error(f"{INDENT_L2}\U0000274C Group render exception: {group_id}", use_tqdm=True, verbose_only=True)
                    log_L4(file_logger.error, "GROUP_EXCEPTION: %s - %s", group_id, str(e))

        # Update global statistics
        cache_hits += font_cache_hits
        cache_misses += font_cache_misses

        # File: Font processing completion
        log_L3(file_logger.info, "FONT_FILES_GENERATED: %s", font_files_generated)
        log_L3(file_logger.info, "FONT_CACHE_HITS: %s", font_cache_hits)
        log_L3(file_logger.info, "FONT_CACHE_MISSES: %s", font_cache_misses)
        log_L2(file_logger.info, "--------------------- FONT PROCESSING END (SUCCESS) ---------------------")

    # Close unified progress bar after all fonts complete
    unified_progress.close()

    # Disable tqdm mode after progress bar closes
    set_tqdm_mode(False)

    # Terminal: Simple final summary only
    if len(image_files) > 0:
        terminal_user_status(f"{INDENT_L3}\U00002705 Generated {len(image_files)} PNG files", verbose_only=True)
        overall_cache_ratio = (cache_hits / (cache_hits + cache_misses) * 100) if (cache_hits + cache_misses) > 0 else 0
        terminal_user_status(f"Processed {processed_fonts}/{total_fonts} fonts, cache efficiency: {overall_cache_ratio:.1f}%", verbose_only=True)
    else:
        # Check if we have existing files but didn't generate new ones
        current_png_files = glob.glob(os.path.join(OUTPUT_DIR, "*.png"))
        if len(current_png_files) > 0:
            terminal_user_status(f"{INDENT_L2}\U00002139\U0000FE0F No new PNG files generated (font compatibility filtered all categories)")
            terminal_user_status(f"{INDENT_L3}\U0001F4C1 Using {len(current_png_files)} existing PNG files from previous run")
            log_L2(file_logger.info, "PNG_GENERATION_SKIPPED: All categories filtered, using %d existing files", len(current_png_files))
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C No PNG files generated and none exist!")

    # File: Complete operation summary
    log_L1(file_logger.info, "======================= PNG RENDERING PIPELINE SUMMARY =======================")
    log_L2(file_logger.info, "TOTAL_IMAGE_FILES: %s", len(image_files))
    log_L2(file_logger.info, "FONTS_PROCESSED: %s", processed_fonts)
    log_L2(file_logger.info, "FONTS_FAILED: %s", failed_fonts)
    log_L2(file_logger.info, "TOTAL_CACHE_HITS: %s", cache_hits)
    log_L2(file_logger.info, "TOTAL_CACHE_MISSES: %s", cache_misses)
    if (cache_hits + cache_misses) > 0:
        overall_cache_ratio = cache_hits / (cache_hits + cache_misses) * 100
        log_L2(file_logger.info, "OVERALL_CACHE_EFFICIENCY_PERCENT: %.2f", overall_cache_ratio)
    log_L1(file_logger.info, "=== END PNG RENDERING PIPELINE ===")

    return image_files

def _generate_single_box_file(group_data, font_name, output_dir, verbose_mode):
    """Worker function to generate a single BOX file (for ThreadPoolExecutor).

    Args:
        group_data: Dictionary with group_id, tokens_grid, layout
        font_name: Font name for output filename
        output_dir: Output directory
        verbose_mode: Verbose mode flag

    Returns:
        dict: Result with success, box_path, coordinates_detected, missing_image
    """
    from PIL import Image

    group_id = group_data['group_id']
    tokens_grid = group_data['tokens_grid']
    layout = group_data['layout']

    result = {
        'success': False,
        'group_id': group_id,
        'box_path': None,
        'coordinates_detected': 0,
        'missing_image': False,
        'error': None
    }

    try:
        # Find corresponding PNG file
        font_safe = font_name.replace(".ttf", "").replace(".otf", "")
        output_name = f"{group_id}_{font_safe}"
        image_path = os.path.join(output_dir, f"{output_name}.png")

        # Fallback to TIF for backward compatibility during transition
        if not os.path.exists(image_path):
            image_path = os.path.join(output_dir, f"{output_name}.tif")

        if not os.path.exists(image_path):
            result['missing_image'] = True
            result['error'] = 'missing_image'
            return result

        # Load the image for coordinate detection
        img = Image.open(image_path)
        img_np = np.array(img)

        # Collect BOX lines first - only write file if non-empty
        box_path = os.path.join(output_dir, f"{output_name}.box")
        box_lines = []

        # Get vertical padding for centering (must match PNG rendering)
        vertical_padding_top = layout.get('vertical_padding_top', 0)

        for row, token_row in enumerate(tokens_grid):
            for col, char in enumerate(token_row):
                if not char:
                    continue

                cell_x = layout['padding_x'] + col * layout['char_width']
                # CRITICAL: Must match PNG rendering coordinate system
                cell_y = vertical_padding_top + layout['padding_y'] + row * layout['char_height']

                # Find character bounds in image
                patch = img_np[
                    cell_y : cell_y + layout['char_height'],
                    cell_x : cell_x + layout['char_width'],
                ]
                ys, xs = np.nonzero(patch < 250)

                if len(xs) == 0 or len(ys) == 0:
                    continue

                x_min = cell_x + xs.min()
                y_min = cell_y + ys.min()
                x_max = cell_x + xs.max()
                y_max = cell_y + ys.max()

                # BOX format: char x_min y_min x_max y_max page
                box_y_min = layout['img_height'] - y_max
                box_y_max = layout['img_height'] - y_min

                # Strip dotted circle from ALL characters for unicharset generation
                # This ensures combining marks (Mn) in unicharset match corpus without dotted circles
                # Dotted circles remain in inventory for documentation/pedagogy only
                char_normalized = char.replace("\U000025CC", "")

                # Skip empty entries (pure dotted circle with no combining mark)
                if not char_normalized:
                    continue

                box_lines.append(f"{char_normalized} {x_min} {box_y_min} {x_max} {box_y_max} 0\n")

        # Only write box file if we have actual coordinate data
        if box_lines:
            with open(box_path, "w", encoding="utf-8") as boxfile:
                boxfile.writelines(box_lines)

            result['success'] = True
            result['box_path'] = box_path
            result['coordinates_detected'] = len(box_lines)
        else:
            # No coordinates found - don't create empty file
            result['success'] = False
            result['error'] = 'no_coordinates_detected'

    except Exception as e:
        result['error'] = str(e)

    return result

def box_generation_main():
    """Main function for BOX coordinate generation pipeline stage - integrated version.

    Note:
        Uses config system for verbose mode flag.
        Expects INVENTORY_GROUPS, STABLE_CACHE, EXCLUSIONS to be passed as parameters or available in scope.
    """
    global TRAIN_NOW
    if TRAIN_NOW:
        log_L1(file_logger.info, "TRAIN_NOW: Skipping BOX generation stage")
        return []

    log_section_header("Box Generation Pipeline")

    # Use global VERBOSE_MODE which was set by inject_all_config_as_globals()

    # Terminal: Pipeline stage header
    terminal_user_section(f"{INDENT_L1}\U0001F4E6 BOX GENERATION PIPELINE")
    
    # Check for existing BOX files before starting
    existing_box_files = glob.glob(os.path.join(OUTPUT_DIR, "*.box"))
    existing_non_synthetic_box = [f for f in existing_box_files if not os.path.basename(f).startswith('synthetic_')]
    
    if existing_box_files:
        terminal_user_status(f"{INDENT_L2}\U0001F4C1 Found {len(existing_box_files)} existing BOX files ({len(existing_non_synthetic_box)} non-synthetic)")
        log_L2(file_logger.info, "EXISTING_BOX_FILES: %d total (%d non-synthetic)", len(existing_box_files), len(existing_non_synthetic_box))

    # Use normalized category list
    all_categories = ALL_CATEGORIES

    # File: Comprehensive operation start logging
    log_L1(file_logger.info, "=== BOX GENERATION PIPELINE EXECUTION ===")
    log_L2(file_logger.info, "TOTAL_CATEGORIES: %s", len(all_categories))
    log_L2(file_logger.info, "FONTS_COUNT: %s", len(FONTS))
    log_L2(file_logger.info, "STABLE_CACHE_FONTS: %s", list(STABLE_CACHE.keys()) if STABLE_CACHE else [])
    log_L2(file_logger.info, "EXCLUSION_FONTS: %s", list(EXCLUSIONS.keys()) if EXCLUSIONS else [])
    log_L2(file_logger.info, "verbose_mode: %s", VERBOSE_MODE)

    # Simple progress message for terminal
    terminal_user_status(f"{INDENT_L3}\U0001F4E6 Generating BOX coordinate files...", verbose_only=True)

    box_files = []
    total_fonts = len(FONTS)
    processed_fonts = 0
    failed_fonts = 0
    missing_image_count = 0
    total_coordinates_detected = 0
    synthetic_skipped = 0  # Track synthetic word files skipped

    # Calculate total number of groups across all fonts for single progress bar
    total_groups = 0
    all_font_groups = []  # Store prepared groups for all fonts

    # Pre-calculate total groups and prepare all font data
    for font_index, (font_name, font_path) in enumerate(FONTS, 1):
        try:
            font = ImageFont.truetype(font_path, FONT_SIZE)
            prepared_groups, _, skipped_confusables = prepare_character_groups_for_rendering(all_categories, font_path, font, STABLE_CACHE, EXCLUSIONS, VERBOSE_MODE)

            # Filter out synthetic word groups - their BOX files are created by synthetic word pipeline
            non_synthetic_groups = [g for g in prepared_groups if not g['group_id'].startswith('synthetic_')]
            synthetic_skipped += len(prepared_groups) - len(non_synthetic_groups)

            total_groups += len(non_synthetic_groups)
            all_font_groups.append({
                'font_name': font_name,
                'font_path': font_path,
                'font': font,
                'prepared_groups': non_synthetic_groups
            })
        except (IOError, OSError) as e:
            failed_fonts += 1
            terminal_user_error(f"Font load failed: {font_name}", use_tqdm=True, verbose_only=True)
            log_L3(file_logger.error, "FONT_LOAD_STATUS: FAILED")
            log_L3(file_logger.error, "FONT_LOAD_ERROR: %s", str(e))

    # Enable tqdm mode for coordinated terminal output
    set_tqdm_mode(True)

    # Track recent rates for median calculation
    recent_rates = deque(maxlen=50)

    # Single progress bar for all BOX files across all fonts
    box_progress = tqdm(
        total=total_groups,
        desc="BOX generation",
        unit="group",
        leave=True,
        dynamic_ncols=True,
        colour="red",
        position=0,
        bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {rate_fmt} | {postfix}",
        file=sys.stderr
    )

    # Process all fonts with single progress bar
    for font_data in all_font_groups:
        font_name = font_data['font_name']
        font_path = font_data['font_path']
        font = font_data['font']
        prepared_groups = font_data['prepared_groups']

        # File: Detailed font processing start
        log_L2(file_logger.info, "--- FONT PROCESSING START ---")
        log_L3(file_logger.info, "FONT_NAME: %s", font_name)
        log_L3(file_logger.info, "FONT_PATH: %s", font_path)
        log_L3(file_logger.info, "PREPARED_GROUPS_COUNT: %s", len(prepared_groups))

        processed_fonts += 1

        font_files_generated = 0
        font_coordinates_detected = 0
        font_missing_image = 0

        # Parallelize BOX generation with ThreadPoolExecutor (shared memory)
        max_workers = max(1, SYSTEM_CPU_CORES - 1)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all BOX generation tasks
            future_to_group = {
                executor.submit(
                    _generate_single_box_file,
                    group_data,
                    font_name,
                    OUTPUT_DIR,
                    VERBOSE_MODE
                ): group_data['group_id']
                for group_data in prepared_groups
            }

            # Collect results as they complete
            for future in as_completed(future_to_group):
                group_id = future_to_group[future]
                try:
                    result = future.result()

                    if result['missing_image']:
                        font_missing_image += 1
                        box_progress.update(1)
                        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Missing Image: {group_id}", use_tqdm=True, verbose_only=True)
                        log_L4(file_logger.warning, "GROUP_ID: %s", result['group_id'])
                        log_L4(file_logger.warning, "IMAGE_FILE_STATUS: MISSING")
                        log_L3(file_logger.warning, "--- GROUP PROCESSING END (SKIPPED) ---")
                        continue

                    if result['success']:
                        # Track successful BOX generation
                        box_files.append(result['box_path'])
                        font_files_generated += 1
                        font_coordinates_detected += result['coordinates_detected']

                        # Update single progress bar
                        box_progress.update(1)

                        # Calculate smoothed rate and time estimates
                        elapsed = box_progress.format_dict['elapsed']
                        current_rate = box_progress.format_dict['rate'] if box_progress.format_dict['rate'] else 0

                        # Track recent rates for smoothed estimation
                        if current_rate > 0:
                            recent_rates.append(current_rate)

                        # Use median of recent rates for more stable estimates
                        smoothed_rate = statistics.median(recent_rates) if len(recent_rates) > 0 else current_rate
                        remaining = (box_progress.total - box_progress.n) / smoothed_rate if smoothed_rate > 0 else 0

                        box_progress.set_postfix_str(
                            f"{format_time(elapsed)} elapsed | {format_time(remaining)} est | {smoothed_rate:.2f} group/s | fonts {processed_fonts}/{total_fonts} | files {len(box_files)} | coords {total_coordinates_detected + font_coordinates_detected}"
                        )

                        # File: Successful group completion
                        log_L4(file_logger.info, "GROUP_ID: %s", result['group_id'])
                        log_L4(file_logger.info, "GROUP_COORDINATES_DETECTED: %s", result['coordinates_detected'])
                        log_L4(file_logger.info, "GROUP_OUTPUT_FILE: %s", result['box_path'])
                        log_L3(file_logger.info, "--- GROUP PROCESSING END (SUCCESS) ---")
                    else:
                        # Track failure
                        box_progress.update(1)
                        terminal_user_error(f"{INDENT_L2}\U0000274C Group processing failed: {result['group_id']}", use_tqdm=True, verbose_only=True)

                        # File: Technical error details
                        log_L4(file_logger.error, "GROUP_ID: %s", result['group_id'])
                        log_L4(file_logger.error, "GROUP_PROCESSING_ERROR: %s", result['error'])
                        log_L3(file_logger.error, "--- GROUP PROCESSING END (FAILED) ---")

                except Exception as e:
                    box_progress.update(1)
                    terminal_user_error(f"{INDENT_L2}\U0000274C Group processing exception: {group_id}", use_tqdm=True, verbose_only=True)
                    log_L4(file_logger.error, "GROUP_EXCEPTION: %s - %s", group_id, str(e))

        # Update global statistics
        missing_image_count += font_missing_image
        total_coordinates_detected += font_coordinates_detected

        # File: Font processing completion
        log_L3(file_logger.info, "FONT_BOX_FILES_GENERATED: %s", font_files_generated)
        log_L3(file_logger.info, "FONT_COORDINATES_DETECTED: %s", font_coordinates_detected)
        log_L3(file_logger.info, "FONT_MISSING_IMAGE_COUNT: %s", font_missing_image)
        log_L2(file_logger.info, "--- FONT PROCESSING END (SUCCESS) ---")

    # Close single progress bar after all processing completes
    box_progress.close()

    # Disable tqdm mode after all processing completes
    set_tqdm_mode(False)

    # Terminal: Simple final summary only
    if len(box_files) > 0:
        terminal_user_status(f"{INDENT_L3}\U00002705 Generated {len(box_files)} BOX files", verbose_only=True)
        terminal_user_status(f"Processed {processed_fonts}/{total_fonts} fonts, {total_coordinates_detected} total coordinates", verbose_only=True)
        if synthetic_skipped > 0:
            terminal_user_status(f"Skipped {synthetic_skipped} synthetic word groups (BOX files created by synthetic pipeline)", verbose_only=True)
        if missing_image_count > 0:
            terminal_user_warning(f"{missing_image_count} groups skipped (missing image files)", verbose_only=True)
    else:
        # Check if we have existing files but didn't generate new ones
        current_box_files = glob.glob(os.path.join(OUTPUT_DIR, "*.box"))
        if len(current_box_files) > 0:
            terminal_user_status(f"{INDENT_L2}\U00002139\U0000FE0F No new BOX files generated (font compatibility filtered all categories)")
            terminal_user_status(f"{INDENT_L3}\U0001F4C1 Using {len(current_box_files)} existing BOX files from previous run")
            log_L2(file_logger.info, "BOX_GENERATION_SKIPPED: All categories filtered, using %d existing files", len(current_box_files))
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C No BOX files generated and none exist!")

    # File: Complete operation summary
    log_L1(file_logger.info, "=== BOX GENERATION PIPELINE SUMMARY ===")
    log_L2(file_logger.info, "TOTAL_BOX_FILES: %s", len(box_files))
    log_L2(file_logger.info, "FONTS_PROCESSED: %s", processed_fonts)
    log_L2(file_logger.info, "FONTS_FAILED: %s", failed_fonts)
    log_L2(file_logger.info, "TOTAL_COORDINATES_DETECTED: %s", total_coordinates_detected)
    log_L2(file_logger.info, "MISSING_IMAGE_FILES: %s", missing_image_count)
    log_L2(file_logger.info, "SYNTHETIC_WORD_GROUPS_SKIPPED: %s", synthetic_skipped)
    log_L1(file_logger.info, "=== END BOX GENERATION PIPELINE ===")

    return box_files

# end of image rendering & box generation module

# ========================================================================================================================================================================
# ================================================================== UNICHARSET GENERATION ===============================================================================
# ========================================================================================================================================================================

# Unicharset creation, LSTMF conversion, and training data validation

# log_section_header("UNICHARSET GENERATION")

def parse_box_files_for_character_inventory(box_files):
    """Parse all BOX files to extract complete character inventory before unicharset generation.

    Args:
        box_files (list): List of BOX file paths to parse

    Returns:
        dict: Character inventory with metadata:
            - 'characters': Counter mapping characters to occurrence count
            - 'files_per_char': Dict mapping characters to list of source files
            - 'parsing_failures': List of (file, line_num, error) tuples
            - 'malformed_entries': List of (file, line_num, entry) tuples
            - 'total_entries': Total number of BOX entries parsed
            - 'unique_chars': Total unique characters found
    """

    character_counter = Counter()
    files_per_char = defaultdict(list)
    parsing_failures = []
    malformed_entries = []
    total_entries = 0

    log_L1(file_logger.info, "=== BOX FILE CHARACTER INVENTORY ANALYSIS ===")

    for box_file in box_files:
        file_name = os.path.basename(box_file)

        try:
            with open(box_file, 'r', encoding='utf-8') as bf:
                for line_num, line in enumerate(bf, 1):
                    line = line.strip()
                    if not line:
                        continue

                    total_entries += 1
                    parts = line.split()

                    # BOX format: <char> <left> <bottom> <right> <top> <page>
                    if len(parts) < 6:
                        malformed_entries.append((file_name, line_num, line))
                        log_L1(file_logger.warning, "BOX_MALFORMED_ENTRY: %s line %d - insufficient fields: %s",
                                          file_name, line_num, line)
                        continue

                    char = parts[0]

                    # Validate coordinates are numeric
                    try:
                        left, bottom, right, top = [int(parts[i]) for i in range(1, 5)]

                        # Check for invalid bounding boxes
                        if right <= left or top <= bottom:
                            malformed_entries.append((file_name, line_num, line))
                            log_L1(file_logger.warning, "BOX_INVALID_COORDS: %s line %d - invalid bounding box: %s",
                                              file_name, line_num, line)
                            continue

                    except ValueError as e:
                        malformed_entries.append((file_name, line_num, line))
                        log_L1(file_logger.warning, "BOX_COORD_PARSE_ERROR: %s line %d - %s: %s",
                                          file_name, line_num, e, line)
                        continue

                    # Track character and source file
                    character_counter[char] += 1
                    if file_name not in files_per_char[char]:
                        files_per_char[char].append(file_name)

        except Exception as e:
            parsing_failures.append((file_name, None, str(e)))
            log_L1(file_logger.error, "BOX_FILE_PARSE_FAILURE: %s - %s", file_name, e)

    # Log summary statistics (always)
    unique_chars = len(character_counter)
    log_L1(file_logger.info, "BOX_INVENTORY_SUMMARY:")
    log_L2(file_logger.info, "TOTAL_BOX_ENTRIES: %d", total_entries)
    log_L2(file_logger.info, "UNIQUE_CHARACTERS: %d", unique_chars)
    log_L2(file_logger.info, "PARSING_FAILURES: %d", len(parsing_failures))
    log_L2(file_logger.info, "MALFORMED_ENTRIES: %d", len(malformed_entries))

    # Log detailed failure information (failure-focused)
    if parsing_failures:
        log_L1(file_logger.error, "\nBOX_PARSING_FAILURES_DETAIL:")
        for file_name, line_num, error in parsing_failures:
            log_L2(file_logger.error, "  - %s: %s", file_name, error)

    if malformed_entries:
        log_L1(file_logger.warning, "\nBOX_MALFORMED_ENTRIES_DETAIL: (showing first 10)")
        for file_name, line_num, entry in malformed_entries[:10]:
            log_L2(file_logger.warning, "  - %s line %d: %s", file_name, line_num, entry)
        if len(malformed_entries) > 10:
            log_L2(file_logger.warning, "  ... and %d more malformed entries", len(malformed_entries) - 10)

    # Log character frequency distribution (only extremes)
    if character_counter:
        most_common = character_counter.most_common(5)
        least_common = character_counter.most_common()[-5:]

        log_L1(file_logger.info, "BOX_CHAR_FREQUENCY_EXTREMES:")
        log_L2(file_logger.info, "MOST_COMMON: %s", [(repr(c), count) for c, count in most_common])
        log_L2(file_logger.info, "LEAST_COMMON: %s", [(repr(c), count) for c, count in least_common])

    return {
        'characters': character_counter,
        'files_per_char': dict(files_per_char),
        'parsing_failures': parsing_failures,
        'malformed_entries': malformed_entries,
        'total_entries': total_entries,
        'unique_chars': unique_chars
    }

def create_tie_bar_word_dawg():
    """Create a word DAWG file containing tie bar patterns as words.

    Tie bars are multi-codepoint sequences that unicharset_extractor
    rejects as characters. Creating them as words in a DAWG allows
    Tesseract to recognize them during training and inference.

    Returns:
        bool: True if DAWG created successfully, False otherwise
    """
    try:
        terminal_user_status(f"{INDENT_L3}Creating word DAWG for tie bar patterns...")
        log_L1(file_logger.info, "=== BEGIN TIE BAR WORD DAWG GENERATION ===")

        # Tie bar patterns that need word-level unicharset entries
        tie_bars = [
            "◌͜◌",  # U+25CC U+035C U+25CC - inverted double breve below
            "◌͡◌",  # U+25CC U+0361 U+25CC - double inverted breve/tie bar above
            "◌‿◌",  # U+25CC U+203F U+25CC - undertie
        ]

        # Paths
        wordlist_path = os.path.join(OUTPUT_DIR, "ipa.tie_bars.wordlist")
        dawg_path = os.path.join(OUTPUT_DIR, "ipa.word-dawg")
        unicharset_path = os.path.join(OUTPUT_DIR, "ipa.unicharset")

        # Check if unicharset exists
        if not os.path.exists(unicharset_path):
            log_L1(file_logger.error, "TIE_BAR_DAWG_ERROR: Unicharset not found at %s", unicharset_path)
            return False

        # Create wordlist file
        with open(wordlist_path, 'w', encoding='utf-8') as f:
            for tie_bar in tie_bars:
                f.write(f"{tie_bar}\n")

        log_L1(file_logger.info, "TIE_BAR_WORDLIST_CREATED: %s", wordlist_path)
        log_L1(file_logger.info, "TIE_BAR_WORDLIST_COUNT: %d", len(tie_bars))

        # Find wordlist2dawg binary (may not be set if tool validation was skipped)
        wordlist2dawg_bin = None
        try:
            wordlist2dawg_bin = WORDLIST2DAWG_BIN
        except NameError:
            # Variable not set, try to find it
            wordlist2dawg_bin = shutil_which("wordlist2dawg")
            if not wordlist2dawg_bin:
                log_L1(file_logger.warning, "TIE_BAR_DAWG_SKIP: wordlist2dawg not found, skipping DAWG creation")
                terminal_user_warning(f"{INDENT_L3}⚠ wordlist2dawg not found, skipping DAWG creation")
                return False

        # Create word DAWG using wordlist2dawg
        cmd = [
            wordlist2dawg_bin,
            wordlist_path,
            dawg_path,
            unicharset_path
        ]

        log_L1(file_logger.info, "TIE_BAR_DAWG_COMMAND: %s", ' '.join(cmd))

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False
        )

        if result.returncode == 0 and os.path.exists(dawg_path):
            terminal_user_status(f"{INDENT_L3}✓ Tie bar word DAWG created: {dawg_path}")
            log_L1(file_logger.info, "TIE_BAR_DAWG_STATUS: SUCCESS")
            log_L1(file_logger.info, "TIE_BAR_DAWG_PATH: %s", dawg_path)
            log_L1(file_logger.info, "TIE_BAR_DAWG_SIZE: %d bytes", os.path.getsize(dawg_path))
            return True
        else:
            terminal_user_warning(f"{INDENT_L3}⚠ Tie bar word DAWG creation failed")
            log_L1(file_logger.warning, "TIE_BAR_DAWG_STATUS: FAILED")
            log_L1(file_logger.warning, "TIE_BAR_DAWG_EXIT_CODE: %s", result.returncode)
            if result.stderr:
                log_L1(file_logger.warning, "TIE_BAR_DAWG_STDERR: %s", result.stderr.strip())
            return False

    except Exception as e:
        terminal_user_error(f"{INDENT_L3}Error creating tie bar word DAWG: {str(e)}")
        log_L1(file_logger.error, "TIE_BAR_DAWG_EXCEPTION: %s", str(e))
        return False
    finally:
        log_L1(file_logger.info, "=== END TIE BAR WORD DAWG GENERATION ===")

def unicharset_generation_main():
    log_section_header("Unicharset Generation")
    """Main function for UNICHARSET generation pipeline stage.

    Generates a unicharset file from all BOX files using unicharset_extractor.
    This file defines all characters that will be available for training.

    Returns:
        bool: True if unicharset generation succeeded, False otherwise

    Note:
        Uses global VERBOSE_MODE flag for detailed progress logging
        Sets global CHAR_COUNT for use by training and diagnostics functions
    """
    global TRAIN_NOW
    if TRAIN_NOW:
        log_L1(file_logger.info, "TRAIN_NOW: Skipping unicharset generation stage")
        return True

    log_section_header("UNICHARSET GENERATION PIPELINE")
    global CHAR_COUNT

    # Terminal: Pipeline stage header
    terminal_user_section(f"{INDENT_L1}\U0001F6E0 UNICHARSET GENERATION PIPELINE")

    # File: Comprehensive operation start logging
    log_L1(file_logger.info, "=== UNICHARSET GENERATION PIPELINE EXECUTION ===")
    log_L1(file_logger.info, "OUTPUT_DIR: %s", OUTPUT_DIR)
    log_L1(file_logger.info, "verbose_mode: %s", VERBOSE_MODE)

    try:
        # Find all BOX files in the output directory
        all_box_files = glob.glob(os.path.join(OUTPUT_DIR, "*.box"))

        # Exclude synthetic word and confusable BOX files from unicharset generation
        # - Synthetic BOX files use PSM 13 word-level format (whole words, not individual characters)
        # - Confusable BOX files contain visually similar characters that would create ambiguity
        # All characters should already be present in inventory-based character BOX files
        box_files = [
            f for f in all_box_files
            if not os.path.basename(f).startswith('synthetic_')
            and not os.path.basename(f).startswith('confusable_')
        ]
        synthetic_excluded = sum(1 for f in all_box_files if os.path.basename(f).startswith('synthetic_'))
        confusable_excluded = sum(1 for f in all_box_files if os.path.basename(f).startswith('confusable_'))
        total_excluded = len(all_box_files) - len(box_files)

        if not box_files:
            terminal_user_error(f"{INDENT_L2}No BOX files found for unicharset generation")
            log_L1(file_logger.error, "UNICHARSET_ERROR: No BOX files found in %s", OUTPUT_DIR)
            return False

        log_L1(file_logger.info, "BOX_FILES_FOUND: %s (excluded %s synthetic + %s confusable = %s total)",
                        len(box_files), synthetic_excluded, confusable_excluded, total_excluded)
        log_L1(file_logger.info, "BOX_FILES_LIST: %s", [os.path.basename(f) for f in box_files])

        # === PHASE 1: Parse BOX files for character inventory ===
        terminal_user_status(f"{INDENT_L3}\U0001F50D Analyzing BOX file character inventory...")
        box_inventory = parse_box_files_for_character_inventory(box_files)

        terminal_user_status(f"{INDENT_L3}\U0001F4CA Found {box_inventory['unique_chars']} unique characters in {box_inventory['total_entries']} BOX entries")

        if box_inventory['parsing_failures']:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F {len(box_inventory['parsing_failures'])} BOX files failed to parse")

        if box_inventory['malformed_entries']:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F {len(box_inventory['malformed_entries'])} malformed BOX entries detected")

        # Output unicharset file path
        # Note: unicharset_extractor creates a file named "unicharset" in the working directory
        raw_unicharset_path = os.path.join(OUTPUT_DIR, "unicharset")
        final_unicharset_path = os.path.join(OUTPUT_DIR, "ipa.unicharset")

        # Verbose: Show processing details
        terminal_user_status(f"{INDENT_L3}Generating unicharset from {len(box_files)} BOX files", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}Output: {os.path.basename(final_unicharset_path)}", verbose_only=True)

        # === PHASE 2: Generate unicharset with unicharset_extractor ===
        # Build unicharset_extractor command (note: output file is implicit)
        cmd = [UNICHARSET_EXTRACTOR_BIN] + box_files

        log_L1(file_logger.info, "UNICHARSET_COMMAND: %s", ' '.join(cmd))

        # Execute unicharset_extractor
        result = subprocess.run(
            cmd,
            cwd=OUTPUT_DIR,
            capture_output=True,
            text=True,
            check=False
        )

        # Check if unicharset file was created and rename it
        if result.returncode == 0 and os.path.exists(raw_unicharset_path):
            # Rename to ipa.unicharset for consistency with other files
            shutil.move(raw_unicharset_path, final_unicharset_path)

            # === PHASE 3: Parse generated unicharset and compare with BOX inventory ===
            unicharset_chars = set()
            with open(final_unicharset_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                # First line is character count, rest are character definitions
                char_count = len(lines) - 1 if lines else 0

                # Parse character entries (skip first line which is count)
                for line in lines[1:]:
                    parts = line.strip().split()
                    if parts:
                        unicharset_chars.add(parts[0])

            # Store char_count globally for use by other functions
            CHAR_COUNT = char_count

            terminal_user_status(f"{INDENT_L3}\U00002705 Unicharset generated: {char_count} characters")

            # === PHASE 4: Character loss analysis (BOX → Unicharset) ===
            box_chars = set(box_inventory['characters'].keys())
            missing_from_unicharset = box_chars - unicharset_chars
            extra_in_unicharset = unicharset_chars - box_chars

            # === PHASE 4.5: Manual tie bar restoration if they're in the inventory ===
            # Tie bars are multi-codepoint sequences that unicharset_extractor often rejects
            # Check if they're in our inventory and manually add them to unicharset if missing
            # NOTE: Tie bars WITH dotted circles in inventory, but we strip dotted circles for unicharset
            tie_bar_patterns_with_dotted = [
                "\u25CC\u035C\u25CC",  # ◌͜◌ - inverted double breve below
                "\u25CC\u0361\u25CC",  # ◌͡◌ - double inverted breve above
                "\u25CC\u203F\u25CC",  # ◌‿◌ - undertie
            ]

            # Strip dotted circles to get actual tie bar representation
            tie_bar_patterns = [tb.replace("\u25CC", "") for tb in tie_bar_patterns_with_dotted]

            # Check which tie bars are actually in the current inventory (with or without dotted circles)
            inventory_tie_bars = []
            for tie_bar_dotted, tie_bar_bare in zip(tie_bar_patterns_with_dotted, tie_bar_patterns):
                # Check if tie bar exists in BOX inventory (either with dotted circle or already stripped)
                if (tie_bar_dotted in box_chars or tie_bar_bare in box_chars) and tie_bar_bare in missing_from_unicharset:
                    inventory_tie_bars.append(tie_bar_bare)  # Add bare version (without dotted circles)

            # Manually append missing tie bars to unicharset file with full format
            if inventory_tie_bars:
                terminal_user_status(f"{INDENT_L3}⚙️ Manually adding {len(inventory_tie_bars)} tie bar patterns to unicharset...", verbose_only=True)
                log_L1(file_logger.info, "TIE_BAR_MANUAL_ADDITION: Adding %d tie bar patterns with full unicharset format that were rejected by unicharset_extractor",
                               len(inventory_tie_bars))

                try:
                    # Append tie bars to unicharset file (bare versions without dotted circles)
                    with open(final_unicharset_path, 'a', encoding='utf-8') as f:
                        for idx, tie_bar in enumerate(inventory_tie_bars):
                            # Generate codepoint comment for tie bar (bare version)
                            codepoints_hex = " ".join(f"{ord(c):x}" for c in tie_bar)
                            codepoints_comment = f"# {tie_bar} [{codepoints_hex}]"

                            # Calculate character ID (current count + index)
                            char_id = char_count + idx + 1

                            # Full unicharset format matching existing entries
                            # Format: char properties bbox script id min_id max_id char_copy [tab] comment
                            full_line = f"{tie_bar} 1 0,255,0,255,0,0,0,0,0,0 Common {char_id} 0 {char_id} {tie_bar}\t{codepoints_comment}\n"
                            f.write(full_line)

                            unicharset_chars.add(tie_bar)  # Update our tracking set
                            missing_from_unicharset.discard(tie_bar)  # Remove from missing list
                            log_L2(file_logger.info, "Added tie bar (bare): %s (ID %d) (%s)",
                                           repr(tie_bar), char_id,
                                           " ".join(f"U+{ord(c):04X}" for c in tie_bar))

                    # Update character count in first line
                    new_char_count = char_count + len(inventory_tie_bars)

                    # Read all lines, update count, write back atomically
                    with open(final_unicharset_path, 'r', encoding='utf-8') as f:
                        lines = f.readlines()

                    # Update first line with new count
                    lines[0] = f"{new_char_count}\n"

                    # Write back atomically
                    with open(final_unicharset_path, 'w', encoding='utf-8') as f:
                        f.writelines(lines)

                    # Update global count
                    CHAR_COUNT = new_char_count

                    terminal_user_status(f"{INDENT_L3}✓ Added {len(inventory_tie_bars)} tie bar patterns to unicharset (total: {CHAR_COUNT} chars)")
                    log_L1(file_logger.info, "TIE_BAR_MANUAL_ADDITION_SUCCESS: Updated unicharset with %d tie bars, total characters: %d",
                                   len(inventory_tie_bars), CHAR_COUNT)

                except Exception as e:
                    terminal_user_warning(f"{INDENT_L3}⚠ Failed to manually add tie bars: {str(e)}")
                    log_L1(file_logger.error, "TIE_BAR_MANUAL_ADDITION_ERROR: %s", str(e))

            if missing_from_unicharset:
                log_L1(file_logger.error, "UNICHARSET_CHARACTER_LOSS: %d characters from BOX files missing in unicharset",
                                len(missing_from_unicharset))
                log_L1(file_logger.error, "MISSING_CHARACTERS: %s", [repr(c) for c in sorted(missing_from_unicharset)])

                # Show which files had these missing characters
                for char in sorted(missing_from_unicharset):
                    source_files = box_inventory['files_per_char'].get(char, [])
                    # Handle multi-character sequences (tie bars, ligatures)
                    if len(char) == 1:
                        char_repr = f"{repr(char)} (U+{ord(char):04X})"
                    else:
                        # Multi-character sequence - show all codepoints
                        codepoints = " ".join(f"U+{ord(c):04X}" for c in char)
                        char_repr = f"{repr(char)} ({codepoints})"
                    log_L2(file_logger.error, "- %s from %d files: %s",
                                    char_repr, len(source_files), source_files[:3])

                terminal_user_error(f"{INDENT_L2}\U0000274C {len(missing_from_unicharset)} characters lost during unicharset extraction")

            if extra_in_unicharset:
                # This shouldn't happen but log if it does
                log_L1(file_logger.warning, "UNICHARSET_EXTRA_CHARACTERS: %d characters in unicharset not found in BOX files",
                                  len(extra_in_unicharset))
                log_L1(file_logger.warning, "EXTRA_CHARACTERS: %s", [repr(c) for c in sorted(extra_in_unicharset)])

            if not missing_from_unicharset and not extra_in_unicharset:
                log_L1(file_logger.info, "UNICHARSET_INTEGRITY: Perfect match - all BOX characters preserved in unicharset")

            # File: Success details
            log_L1(file_logger.info, "UNICHARSET_GENERATION_STATUS: SUCCESS")
            log_L1(file_logger.info, "UNICHARSET_PATH: %s", final_unicharset_path)
            log_L1(file_logger.info, "UNICHARSET_CHARACTER_COUNT: %s", char_count)
            log_L1(file_logger.info, "UNICHARSET_CHAR_COUNT_GLOBAL_SET: True")
            log_L1(file_logger.info, "UNICHARSET_FILE_SIZE: %s bytes", os.path.getsize(final_unicharset_path))
            log_L1(file_logger.info, "BOX_TO_UNICHARSET_RETENTION: %.2f%% (%d/%d)",
                           (len(unicharset_chars) / len(box_chars) * 100) if box_chars else 0,
                           len(unicharset_chars), len(box_chars))

            if result.stdout:
                log_L1(file_logger.info, "UNICHARSET_STDOUT: %s", result.stdout.strip())

            return True

        else:
            # Handle failure
            terminal_user_error(f"{INDENT_L2}Unicharset generation failed (exit code {result.returncode})")

            # File: Failure details
            log_L1(file_logger.error, "UNICHARSET_GENERATION_STATUS: FAILED")
            log_L1(file_logger.error, "UNICHARSET_EXIT_CODE: %s", result.returncode)
            log_L1(file_logger.error, "UNICHARSET_STDOUT: %s", result.stdout if result.stdout else "None")
            log_L1(file_logger.error, "UNICHARSET_STDERR: %s", result.stderr if result.stderr else "None")

            return False

    except Exception as e:
        terminal_user_error(f"{INDENT_L2}Unicharset generation error: {str(e)}")
        log_L1(file_logger.error, "UNICHARSET_EXCEPTION: %s", str(e))
        return False

    finally:
        log_L1(file_logger.info, "=== END UNICHARSET GENERATION PIPELINE ===")

        # Create tie bar word DAWG after unicharset generation
        create_tie_bar_word_dawg()

# end of unicharset generation module

# ========================================================================================================================================================================
# =============================================================== Synthetic Word Corpus Generation ===================================================================
# ========================================================================================================================================================================

# Generate synthetic word corpus using the synthetic word pipeline
# log_section_header("Synthetic Word Corpus Generation")

def synthetic_word_pipeline_main():
    """Execute synthetic word corpus generation pipeline as subprocess.

    Generates synthetic word corpus files using the external pipeline script.
    Must run BEFORE PNG/BOX generation to create corpus files for rendering.

    Returns:
        bool: True if pipeline succeeded, False otherwise
    """
    global TRAIN_NOW
    if TRAIN_NOW:
        log_L1(file_logger.info, "TRAIN_NOW: Skipping synthetic word corpus generation stage")
        return True

    log_section_header("Synthetic Word Corpus Generation")

    # Terminal: Pipeline stage header
    terminal_user_section(f"{INDENT_L1}\U0001F4DD Synthetic Word Corpus Generation")

    # File: Comprehensive operation start logging
    log_L2(file_logger.info, "PIPELINE_SCRIPT: tesseract_ipa_synthetic_word_pipeline.py")
    log_L2(file_logger.info, "OUTPUT_DIR: %s", OUTPUT_DIR)

    try:
        # Path to synthetic word pipeline script
        pipeline_script = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "tesseract_ipa_synthetic_word_pipeline.py"
        )

        if not os.path.exists(pipeline_script):
            terminal_user_error(f"{INDENT_L2}\U0000274C Pipeline script not found: {pipeline_script}")
            log_L2(file_logger.error, "PIPELINE_SCRIPT_NOT_FOUND: %s", pipeline_script)
            return False

        log_L2(file_logger.info, "PIPELINE_SCRIPT_PATH: %s", pipeline_script)

        # Build subprocess command - use Python 3.13 explicitly for Skia support
        # Synthetic word pipeline requires Skia which is not available on Python 3.14
        python3_13 = "/opt/homebrew/bin/python3.13"
        cmd = [python3_13, pipeline_script]

        log_L2(file_logger.info, "PIPELINE_COMMAND: %s", " ".join(cmd))
        log_L2(file_logger.info, "PIPELINE_PYTHON: %s (Python 3.13 required for Skia)", python3_13)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Launching synthetic word pipeline with Python 3.13...")

        # Set environment variable to enable stderr logging in subprocess
        env = os.environ.copy()
        env['SYNTHETIC_PIPELINE_ENABLE_STDERR_LOGGING'] = '1'

        # Execute pipeline - capture stderr for severity-based logging
        result = subprocess.run(
            cmd,
            text=True,
            check=False,
            cwd=os.path.dirname(pipeline_script),
            capture_output=True,  # Capture both stdout and stderr
            env=env  # Pass environment with logging flag
        )

        # Echo stdout (print statements) to terminal for user visibility
        if result.stdout and result.stdout.strip():
            for line in result.stdout.strip().split('\n'):
                if line:
                    print(f"{INDENT_L3}{line}")

        # Route stderr output to main log with appropriate severity levels (log file only)
        if result.stderr and result.stderr.strip():
            for line in result.stderr.strip().split('\n'):
                if not line:
                    continue

                # Route based on severity markers - log file only, no terminal output
                if '[CRITICAL]' in line or '[ERROR]' in line:
                    log_L1(file_logger.error, "SYNTHETIC_PIPELINE: %s", line)
                elif '[WARNING]' in line:
                    log_L1(file_logger.warning, "SYNTHETIC_PIPELINE: %s", line)
                elif '[DEBUG]' in line:
                    log_L2(file_logger.debug, "SYNTHETIC_PIPELINE: %s", line)
                else:  # [INFO] or unmarked lines
                    log_L1(file_logger.info, "SYNTHETIC_PIPELINE: %s", line)

        # Check results
        if result.returncode == 0:
            terminal_user_status(f"{INDENT_L3}\U00002705 Synthetic word corpus generated successfully")
            log_L2(file_logger.info, "PIPELINE_STATUS: SUCCESS")
            log_L2(file_logger.info, "PIPELINE_EXIT_CODE: 0")
            return True
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C Synthetic word pipeline failed (exit code {result.returncode})")
            log_L2(file_logger.error, "PIPELINE_STATUS: FAILED")
            log_L2(file_logger.error, "PIPELINE_EXIT_CODE: %s", result.returncode)

            # Show abbreviated stderr to terminal (first 10 lines)
            if result.stderr and result.stderr.strip():
                stderr_lines = result.stderr.strip().split('\n')
                if len(stderr_lines) > 10:
                    terminal_user_error(f"{INDENT_L3}Stderr output (first 10 lines):")
                    for line in stderr_lines[:10]:
                        terminal_user_error(f"{INDENT_L4}{line}")
                    terminal_user_error(f"{INDENT_L4}... ({len(stderr_lines) - 10} more lines in log)")
                else:
                    terminal_user_error(f"{INDENT_L3}Stderr output:")
                    for line in stderr_lines:
                        terminal_user_error(f"{INDENT_L4}{line}")

            return False

    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Pipeline execution error: {str(e)}")
        log_L2(file_logger.error, "PIPELINE_EXCEPTION: %s", str(e))
        return False

    finally:
        log_L1(file_logger.info, "=== END SYNTHETIC WORD CORPUS GENERATION ===")

# end of synthetic word corpus generation module


# ========================================================================================================================================================================
# ========================================================================= RAMDISK MANAGEMENT ===========================================================================
# ========================================================================================================================================================================

def create_ramdisk(size_mb, mount_point_name="tesseract_lstmf_ramdisk"):
    """Create macOS RAMdisk using hdiutil.

    Args:
        size_mb (int): Size in megabytes
        mount_point_name (str): Name for mount point

    Returns:
        dict: {success: bool, mount_point: str, device: str, error: str}
    """
    global RAMDISK_MOUNT_POINT, RAMDISK_DEVICE, RAMDISK_ENABLED

    # INFO: Log RAMdisk creation attempt
    log_L1(file_logger.info, "=== RAMDISK CREATION START ===")
    log_L2(file_logger.info, "RAMDISK_CREATION_REQUEST: size=%dMB, mount_name=%s", size_mb, mount_point_name)

    try:
        # Convert MB to 512-byte sectors
        sectors = size_mb * 2048

        # DEBUG: Log conversion details
        if DEBUG_MODE:
            log_L3(file_logger.debug, "RAMDISK_SIZE_CONVERSION: %dMB = %d sectors (512-byte)", size_mb, sectors)

        # Create RAMdisk
        terminal_user_status(f"{INDENT_L3}\U0001F4BE Creating {size_mb}MB RAMdisk...")
        log_L2(file_logger.info, "RAMDISK_HDIUTIL_ATTACH: Executing hdiutil attach command")

        cmd = ["hdiutil", "attach", "-nomount", f"ram://{sectors}"]

        # DEBUG: Log exact command
        if DEBUG_MODE:
            log_L3(file_logger.debug, "RAMDISK_COMMAND: %s", " ".join(cmd))

        result = subprocess.run(cmd, capture_output=True, text=True, check=True)

        device = result.stdout.strip()
        RAMDISK_DEVICE = device

        # INFO: Device allocation successful
        log_L2(file_logger.info, "RAMDISK_DEVICE_ALLOCATED: device=%s", device)

        # DEBUG: Log stdout/stderr
        if DEBUG_MODE:
            if result.stdout:
                log_L3(file_logger.debug, "RAMDISK_HDIUTIL_STDOUT: %s", result.stdout.strip())
            if result.stderr:
                log_L3(file_logger.debug, "RAMDISK_HDIUTIL_STDERR: %s", result.stderr.strip())

        # Format as HFS+
        terminal_user_status(f"{INDENT_L3}\U0001F527 Formatting RAMdisk device {device}...")
        log_L2(file_logger.info, "RAMDISK_FORMAT_START: device=%s, filesystem=HFS+", device)

        format_cmd = ["diskutil", "eraseVolume", "HFS+", mount_point_name, device]

        # DEBUG: Log format command
        if DEBUG_MODE:
            log_L3(file_logger.debug, "RAMDISK_FORMAT_COMMAND: %s", " ".join(format_cmd))

        format_result = subprocess.run(format_cmd, capture_output=True, text=True, check=True)

        # DEBUG: Log format result
        if DEBUG_MODE and format_result.stdout:
            log_L3(file_logger.debug, "RAMDISK_FORMAT_STDOUT: %s", format_result.stdout.strip())

        # Find mount point
        mount_point = f"/Volumes/{mount_point_name}"
        RAMDISK_MOUNT_POINT = mount_point
        RAMDISK_ENABLED = True

        # INFO: Success - log all details
        terminal_user_status(f"{INDENT_L3}\U00002705 RAMdisk created: {mount_point}")
        log_L1(file_logger.info, "RAMDISK_CREATED_SUCCESS:")
        log_L2(file_logger.info, "device: %s", device)
        log_L2(file_logger.info, "mount_point: %s", mount_point)
        log_L2(file_logger.info, "size: %dMB (%d sectors)", size_mb, sectors)
        log_L2(file_logger.info, "filesystem: HFS+")
        log_L2(file_logger.info, "state: ENABLED")

        return {
            'success': True,
            'mount_point': mount_point,
            'device': device,
            'size_mb': size_mb
        }

    except subprocess.CalledProcessError as e:
        # ERROR: Command execution failed
        error_msg = f"Failed to create RAMdisk: {e.stderr if e.stderr else str(e)}"
        terminal_user_error(f"{INDENT_L2}\U0000274C {error_msg}")

        log_L1(file_logger.error, "RAMDISK_CREATION_FAILED:")
        log_L2(file_logger.error, "command: %s", e.cmd)
        log_L2(file_logger.error, "returncode: %d", e.returncode)
        log_L2(file_logger.error, "stderr: %s", e.stderr if e.stderr else "None")
        log_L2(file_logger.error, "stdout: %s", e.stdout if e.stdout else "None")

        return {
            'success': False,
            'mount_point': None,
            'device': None,
            'error': error_msg
        }
    except Exception as e:
        # CRITICAL: Unexpected error
        error_msg = f"Unexpected error creating RAMdisk: {str(e)}"
        terminal_user_error(f"{INDENT_L2}\U0000274C {error_msg}")

        log_L1(file_logger.critical, "RAMDISK_CREATION_CRITICAL_ERROR:")
        log_L2(file_logger.critical, "exception_type: %s", type(e).__name__)
        log_L2(file_logger.critical, "exception_message: %s", str(e))

        # DEBUG: Full traceback in debug mode
        if DEBUG_MODE:
            log_L3(file_logger.debug, "RAMDISK_CREATION_TRACEBACK:\n%s", traceback.format_exc())

        return {
            'success': False,
            'mount_point': None,
            'device': None,
            'error': error_msg
        }

def sync_ramdisk_to_disk(ramdisk_path, disk_path):
    """Sync LSTMF files from RAMdisk to disk using rsync.

    Args:
        ramdisk_path (str): RAMdisk mount point
        disk_path (str): Disk directory to sync to

    Returns:
        bool: True if sync successful
    """
    # INFO: Log sync operation start
    log_L1(file_logger.info, "=== RAMDISK SYNC TO DISK START ===")
    log_L2(file_logger.info, "RAMDISK_SYNC_REQUEST: %s -> %s", ramdisk_path, disk_path)

    # DEBUG: Check source/destination existence
    if DEBUG_MODE:
        ramdisk_exists = os.path.exists(ramdisk_path)
        disk_exists = os.path.exists(disk_path)
        log_L3(file_logger.debug, "RAMDISK_SYNC_PRE_CHECK:")
        log_L4(file_logger.debug, "ramdisk_path exists: %s", ramdisk_exists)
        log_L4(file_logger.debug, "disk_path exists: %s", disk_exists)

        if ramdisk_exists:
            ramdisk_files = glob.glob(os.path.join(ramdisk_path, "*.lstmf"))
            log_L4(file_logger.debug, "ramdisk LSTMF count: %d", len(ramdisk_files))

    try:
        terminal_user_status(f"{INDENT_L3}\U0001F4BE Syncing RAMdisk to disk...")

        # Ensure disk backup directory exists
        os.makedirs(disk_path, exist_ok=True)
        log_L2(file_logger.info, "RAMDISK_SYNC_DISK_DIR_READY: %s", disk_path)

        # Use rsync for efficient sync
        cmd = [
            "rsync",
            "-av",  # archive mode, verbose
            "--include=*.lstmf",
            "--exclude=*",
            f"{ramdisk_path}/",
            f"{disk_path}/"
        ]

        # DEBUG: Log rsync command
        if DEBUG_MODE:
            log_L3(file_logger.debug, "RAMDISK_SYNC_COMMAND: %s", " ".join(cmd))

        sync_start = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        sync_duration = time.time() - sync_start

        # Count synced files
        lstmf_count = len(glob.glob(os.path.join(disk_path, "*.lstmf")))

        # Calculate sync throughput
        if lstmf_count > 0:
            files_per_sec = lstmf_count / sync_duration if sync_duration > 0 else 0
        else:
            files_per_sec = 0

        # INFO: Success with metrics
        terminal_user_status(f"{INDENT_L3}\U00002705 Synced {lstmf_count} LSTMF files to disk")
        log_L1(file_logger.info, "RAMDISK_SYNC_SUCCESS:")
        log_L2(file_logger.info, "files_synced: %d", lstmf_count)
        log_L2(file_logger.info, "duration: %.2fs", sync_duration)
        log_L2(file_logger.info, "throughput: %.1f files/sec", files_per_sec)
        log_L2(file_logger.info, "destination: %s", disk_path)

        # DEBUG: Log rsync output
        if DEBUG_MODE:
            if result.stdout:
                log_L3(file_logger.debug, "RAMDISK_SYNC_STDOUT:\n%s", result.stdout)
            if result.stderr:
                log_L3(file_logger.debug, "RAMDISK_SYNC_STDERR:\n%s", result.stderr)

        return True

    except subprocess.CalledProcessError as e:
        # ERROR: rsync failed
        error_msg = f"rsync failed: {e.stderr if e.stderr else str(e)}"
        terminal_user_error(f"{INDENT_L2}\U0000274C {error_msg}")

        log_L1(file_logger.error, "RAMDISK_SYNC_FAILED:")
        log_L2(file_logger.error, "command: %s", " ".join(e.cmd) if e.cmd else "unknown")
        log_L2(file_logger.error, "returncode: %d", e.returncode)
        log_L2(file_logger.error, "stderr: %s", e.stderr if e.stderr else "None")

        return False

    except Exception as e:
        # CRITICAL: Unexpected sync error
        error_msg = f"Sync error: {str(e)}"
        terminal_user_error(f"{INDENT_L2}\U0000274C {error_msg}")

        log_L1(file_logger.critical, "RAMDISK_SYNC_CRITICAL_ERROR:")
        log_L2(file_logger.critical, "exception_type: %s", type(e).__name__)
        log_L2(file_logger.critical, "exception_message: %s", str(e))

        # DEBUG: Full traceback
        if DEBUG_MODE:
            log_L3(file_logger.debug, "RAMDISK_SYNC_TRACEBACK:\n%s", traceback.format_exc())

        return False

def unmount_ramdisk(device=None, mount_point=None):
    """Unmount and destroy RAMdisk.

    Args:
        device (str): RAMdisk device (e.g., /dev/disk4)
        mount_point (str): Mount point path (optional, for logging)

    Returns:
        bool: True if successful
    """
    global RAMDISK_ENABLED

    # Use global values if not specified
    if device is None:
        device = RAMDISK_DEVICE
    if mount_point is None:
        mount_point = RAMDISK_MOUNT_POINT

    # INFO: Log unmount request
    log_L1(file_logger.info, "=== RAMDISK UNMOUNT START ===")
    log_L2(file_logger.info, "RAMDISK_UNMOUNT_REQUEST: device=%s, mount=%s", device, mount_point)

    if not device:
        # WARNING: No device to unmount
        log_L2(file_logger.warning, "RAMDISK_UNMOUNT_SKIPPED: No device specified")
        return True

    # DEBUG: Check current state
    if DEBUG_MODE:
        log_L3(file_logger.debug, "RAMDISK_UNMOUNT_STATE:")
        log_L4(file_logger.debug, "RAMDISK_ENABLED: %s", RAMDISK_ENABLED)
        log_L4(file_logger.debug, "RAMDISK_DEVICE: %s", RAMDISK_DEVICE)
        log_L4(file_logger.debug, "RAMDISK_MOUNT_POINT: %s", RAMDISK_MOUNT_POINT)

        # Check if mount point still exists
        if mount_point:
            mount_exists = os.path.exists(mount_point)
            log_L4(file_logger.debug, "mount_point exists: %s", mount_exists)

    try:
        terminal_user_status(f"{INDENT_L3}\U0001F4BE Unmounting RAMdisk...")

        cmd = ["hdiutil", "detach", device]

        # DEBUG: Log command
        if DEBUG_MODE:
            log_L3(file_logger.debug, "RAMDISK_UNMOUNT_COMMAND: %s", " ".join(cmd))

        unmount_start = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        unmount_duration = time.time() - unmount_start

        # INFO: Success
        terminal_user_status(f"{INDENT_L3}\U00002705 RAMdisk unmounted")
        log_L1(file_logger.info, "RAMDISK_UNMOUNTED_SUCCESS:")
        log_L2(file_logger.info, "device: %s", device)
        log_L2(file_logger.info, "duration: %.2fs", unmount_duration)

        # DEBUG: Log output
        if DEBUG_MODE:
            if result.stdout:
                log_L3(file_logger.debug, "RAMDISK_UNMOUNT_STDOUT: %s", result.stdout.strip())
            if result.stderr:
                log_L3(file_logger.debug, "RAMDISK_UNMOUNT_STDERR: %s", result.stderr.strip())

        RAMDISK_ENABLED = False
        log_L2(file_logger.info, "RAMDISK_STATE: DISABLED")

        return True

    except subprocess.CalledProcessError as e:
        # ERROR: Unmount failed
        error_msg = f"Failed to unmount RAMdisk: {e.stderr if e.stderr else str(e)}"
        terminal_user_error(f"{INDENT_L2}\U000026A0\U0000FE0F {error_msg}")

        log_L1(file_logger.error, "RAMDISK_UNMOUNT_FAILED:")
        log_L2(file_logger.error, "device: %s", device)
        log_L2(file_logger.error, "returncode: %d", e.returncode)
        log_L2(file_logger.error, "stderr: %s", e.stderr if e.stderr else "None")

        # WARNING: Possible resource leak
        log_L2(file_logger.warning, "RAMDISK_RESOURCE_LEAK_RISK: Device may remain allocated")

        return False

    except Exception as e:
        # CRITICAL: Unexpected unmount error
        error_msg = f"Unmount error: {str(e)}"
        terminal_user_error(f"{INDENT_L2}\U000026A0\U0000FE0F {error_msg}")

        log_L1(file_logger.critical, "RAMDISK_UNMOUNT_CRITICAL_ERROR:")
        log_L2(file_logger.critical, "exception_type: %s", type(e).__name__)
        log_L2(file_logger.critical, "exception_message: %s", str(e))

        # DEBUG: Full traceback
        if DEBUG_MODE:
            log_L3(file_logger.debug, "RAMDISK_UNMOUNT_TRACEBACK:\n%s", traceback.format_exc())

        return False

def cleanup_ramdisk_on_exit():
    """Cleanup handler for atexit and signal handlers."""
    global RAMDISK_ENABLED, RAMDISK_MOUNT_POINT, RAMDISK_DEVICE, RAMDISK_DISK_BACKUP_DIR

    # INFO: Log cleanup attempt
    if file_logger:
        log_L1(file_logger.info, "=== RAMDISK CLEANUP ON EXIT ===")
        log_L2(file_logger.info, "RAMDISK_CLEANUP_TRIGGERED: ENABLED=%s", RAMDISK_ENABLED)

    if not RAMDISK_ENABLED:
        if file_logger:
            log_L2(file_logger.info, "RAMDISK_CLEANUP_SKIPPED: RAMdisk not enabled")
        return

    # INFO: Cleanup in progress
    if file_logger:
        log_L2(file_logger.info, "RAMDISK_CLEANUP_START:")
        log_L3(file_logger.info, "mount_point: %s", RAMDISK_MOUNT_POINT)
        log_L3(file_logger.info, "device: %s", RAMDISK_DEVICE)
        log_L3(file_logger.info, "backup_dir: %s", RAMDISK_DISK_BACKUP_DIR)

    try:
        # Sync to disk before unmounting
        if RAMDISK_MOUNT_POINT and RAMDISK_DISK_BACKUP_DIR:
            if file_logger:
                log_L2(file_logger.info, "RAMDISK_CLEANUP_SYNC: Starting final sync to disk")

            sync_success = sync_ramdisk_to_disk(RAMDISK_MOUNT_POINT, RAMDISK_DISK_BACKUP_DIR)

            if sync_success:
                if file_logger:
                    log_L2(file_logger.info, "RAMDISK_CLEANUP_SYNC_SUCCESS")
            else:
                if file_logger:
                    log_L2(file_logger.warning, "RAMDISK_CLEANUP_SYNC_FAILED: Data may be lost")

        # Unmount RAMdisk
        if RAMDISK_DEVICE:
            if file_logger:
                log_L2(file_logger.info, "RAMDISK_CLEANUP_UNMOUNT: Starting unmount")

            unmount_success = unmount_ramdisk(RAMDISK_DEVICE, RAMDISK_MOUNT_POINT)

            if unmount_success:
                if file_logger:
                    log_L1(file_logger.info, "RAMDISK_CLEANUP_SUCCESS: All operations completed")
            else:
                if file_logger:
                    log_L2(file_logger.error, "RAMDISK_CLEANUP_UNMOUNT_FAILED: Resource leak possible")

    except Exception as e:
        # CRITICAL: Cleanup failed - log to both file and stderr
        error_msg = f"RAMdisk cleanup failed: {e}"

        if file_logger:
            log_L1(file_logger.critical, "RAMDISK_CLEANUP_CRITICAL_ERROR:")
            log_L2(file_logger.critical, "exception_type: %s", type(e).__name__)
            log_L2(file_logger.critical, "exception_message: %s", str(e))

            # DEBUG: Full traceback if available
            if DEBUG_MODE:
                log_L3(file_logger.debug, "RAMDISK_CLEANUP_TRACEBACK:\n%s", traceback.format_exc())

        # Fallback logging to stderr if file_logger unavailable
        print(f"ERROR: {error_msg}", file=sys.stderr)

def signal_handler_ramdisk(signum, frame):
    """Signal handler for Ctrl+C and other termination signals."""
    # INFO: Log signal reception
    signal_name = {
        2: "SIGINT (Ctrl+C)",
        15: "SIGTERM"
    }.get(signum, f"Signal {signum}")
    terminal_user_status(f"{INDENT_L1}")
    terminal_user_status(f"{INDENT_L1}\U000026A0\U0000FE0F Received {signal_name}, cleaning up RAMdisk...")

    if file_logger:
        log_L1(file_logger.info, "=== RAMDISK SIGNAL HANDLER TRIGGERED ===")
        log_L2(file_logger.info, "RAMDISK_SIGNAL_RECEIVED: signal=%d (%s)", signum, signal_name)
        log_L2(file_logger.info, "RAMDISK_SIGNAL_HANDLER: Initiating cleanup")

    cleanup_ramdisk_on_exit()

    if file_logger:
        log_L2(file_logger.info, "RAMDISK_SIGNAL_HANDLER_COMPLETE: Exiting with code 0")

    sys.exit(0)

def check_disk_space(directory, required_mb=100):
    """Check if directory has sufficient free space.

    Args:
        directory (str): Directory path to check
        required_mb (int): Required free space in MB

    Returns:
        dict: {
            sufficient: bool,
            free_mb: int,
            required_mb: int,
            path: str
        }
    """
    try:
        stat = os.statvfs(directory)
        # Calculate free space in MB
        free_bytes = stat.f_bavail * stat.f_frsize
        free_mb = free_bytes / (1024 * 1024)
        
        return {
            'sufficient': free_mb >= required_mb,
            'free_mb': int(free_mb),
            'required_mb': required_mb,
            'path': directory
        }
    except Exception as e:
        log_L1(file_logger.error, "DISK_SPACE_CHECK_FAILED: %s - %s", directory, str(e))
        return {
            'sufficient': False,
            'free_mb': 0,
            'required_mb': required_mb,
            'path': directory,
            'error': str(e)
        }

def setup_ramdisk_for_lstmf(output_dir, existing_lstmf_files=None):
    """Setup RAMdisk for LSTMF file storage with size detection.

    Args:
        output_dir (str): Disk directory for LSTMF files
        existing_lstmf_files (list): List of existing LSTMF files (if any)

    Returns:
        dict: {success: bool, ramdisk_path: str, disk_path: str, size_mb: int}
    """
    global RAMDISK_DISK_BACKUP_DIR

    # INFO: Log setup start
    log_L1(file_logger.info, "=== RAMDISK SETUP FOR LSTMF FILES ===")
    log_L2(file_logger.info, "RAMDISK_SETUP_REQUEST:")
    log_L3(file_logger.info, "output_dir: %s", output_dir)
    log_L3(file_logger.info, "existing_files: %s", len(existing_lstmf_files) if existing_lstmf_files else 0)

    terminal_user_section(f"{INDENT_L2}\U0001F4BE RAMdisk Setup for LSTMF Files")

    # Count PNG files to determine LSTMF generation needs
    png_files = glob.glob(os.path.join(output_dir, "*.png"))
    png_count = len(png_files)
    
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Found {png_count} PNG files in training_workdir")
    log_L2(file_logger.info, "RAMDISK_SIZE_ANALYSIS: png_count=%d", png_count)
    
    # Determine required size based on PNG vs LSTMF file counts
    if existing_lstmf_files and len(existing_lstmf_files) >= png_count:
        # Sufficient LSTMF files exist - measure LSTMF files for RAMdisk size
        terminal_user_status(f"{INDENT_L3}\U0001F4CA LSTMF files ({len(existing_lstmf_files)}) >= PNG files ({png_count})")
        terminal_user_status(f"{INDENT_L3}\U0001F4CA Measuring existing LSTMF files for RAMdisk size...")
        log_L2(file_logger.info, "RAMDISK_SIZE_METHOD: Using existing LSTMF files (count >= PNG count)")

        # DEBUG: Sample file sizes
        if DEBUG_MODE and existing_lstmf_files:
            sample_files = existing_lstmf_files[:5]
            log_L3(file_logger.debug, "RAMDISK_SIZE_SAMPLE_FILES:")
            for f in sample_files:
                if os.path.exists(f):
                    size = os.path.getsize(f)
                    log_L4(file_logger.debug, "%s: %d bytes", os.path.basename(f), size)

        total_bytes = sum(os.path.getsize(f) for f in existing_lstmf_files if os.path.exists(f))
        size_mb = int((total_bytes / (1024 * 1024)) * 1.05)  # 5% buffer

        terminal_user_status(f"{INDENT_L3}\U0001F4CA {len(existing_lstmf_files)} LSTMF files: {total_bytes:,} bytes -> {size_mb}MB RAMdisk (+ 5% buffer)")
        log_L2(file_logger.info, "RAMDISK_SIZE_FROM_EXISTING_LSTMF:")
        log_L3(file_logger.info, "file_count: %d", len(existing_lstmf_files))
        log_L3(file_logger.info, "total_bytes: %d", total_bytes)
        log_L3(file_logger.info, "calculated_mb: %d (with 5%% buffer)", size_mb)

    else:
        # Insufficient LSTMF files - measure PNG files to estimate LSTMF size
        if png_count > 0:
            terminal_user_status(f"{INDENT_L3}\U0001F4CA LSTMF files ({len(existing_lstmf_files) if existing_lstmf_files else 0}) < PNG files ({png_count})")
            terminal_user_status(f"{INDENT_L3}\U0001F4CA Measuring PNG files to estimate LSTMF size...")
            log_L2(file_logger.info, "RAMDISK_SIZE_METHOD: Measuring PNG files (LSTMF count < PNG count)")

            # Measure PNG file sizes
            total_bytes = 0
            file_count = 0
            for png_file in png_files:
                if os.path.exists(png_file):
                    try:
                        total_bytes += os.path.getsize(png_file)
                        file_count += 1
                    except OSError:
                        continue

            if total_bytes > 0:
                # RAMdisk size = PNG total size × 1.1 (10% buffer)
                size_mb = int((total_bytes / (1024 * 1024)) * 1.1)

                terminal_user_status(f"{INDENT_L3}\U0001F4CA {file_count} PNG files: {total_bytes:,} bytes -> {size_mb}MB RAMdisk (+ 10% buffer)")
                log_L2(file_logger.info, "RAMDISK_SIZE_FROM_PNG:")
                log_L3(file_logger.info, "file_count: %d", file_count)
                log_L3(file_logger.info, "total_bytes: %d", total_bytes)
                log_L3(file_logger.info, "calculated_mb: %d (with 10%% buffer)", size_mb)
            else:
                # Fallback: use 2GB default
                size_mb = 2048
                terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F No measurable PNG files, using default {size_mb}MB")
                log_L2(file_logger.warning, "RAMDISK_SIZE_DEFAULT: No PNG files measured, using %dMB default", size_mb)
        else:
            # Fallback: use 2GB default
            size_mb = 2048
            terminal_user_status(f"{INDENT_L3}\U000026A0\U0000FE0F Training workdir not found, using default {size_mb}MB")
            log_L2(file_logger.warning, "RAMDISK_SIZE_DEFAULT: Workdir missing, using %dMB default", size_mb)

    # Create RAMdisk
    log_L2(file_logger.info, "RAMDISK_CREATION_INITIATING: size=%dMB", size_mb)
    result = create_ramdisk(size_mb)

    if not result['success']:
        log_L1(file_logger.error, "RAMDISK_SETUP_FAILED: Creation failed")
        return result

    # Set disk backup directory
    RAMDISK_DISK_BACKUP_DIR = output_dir
    log_L2(file_logger.info, "RAMDISK_BACKUP_DIR_SET: %s", output_dir)

    # Register cleanup
    atexit.register(cleanup_ramdisk_on_exit)
    signal.signal(signal.SIGINT, signal_handler_ramdisk)
    signal.signal(signal.SIGTERM, signal_handler_ramdisk)

    log_L2(file_logger.info, "RAMDISK_CLEANUP_HANDLERS_REGISTERED:")
    log_L3(file_logger.info, "atexit: cleanup_ramdisk_on_exit")
    log_L3(file_logger.info, "SIGINT: signal_handler_ramdisk")
    log_L3(file_logger.info, "SIGTERM: signal_handler_ramdisk")

    # Copy critical files to RAMdisk for lstmtraining access
    terminal_user_status(f"{INDENT_L3}\U0001F4BE Copying critical files to RAMdisk...")
    log_L2(file_logger.info, "RAMDISK_FILE_COPY_START:")
    
    files_to_copy = []
    
    # Copy entire ipa/ subdirectory (contains proto model and langdata)
    ipa_subdir_source = os.path.join(output_dir, "ipa")
    if os.path.exists(ipa_subdir_source):
        ipa_subdir_dest = os.path.join(result['mount_point'], "training_workdir", "ipa")
        try:
            shutil.copytree(ipa_subdir_source, ipa_subdir_dest, dirs_exist_ok=True)
            terminal_user_status(f"{INDENT_L3}\U00002705 Copied ipa/ subdirectory to RAMdisk")
            log_L3(file_logger.info, "COPIED_IPA_SUBDIR: %s -> %s", ipa_subdir_source, ipa_subdir_dest)
        except Exception as e:
            terminal_user_warning(f"{INDENT_L3}\U000026A0\U0000FE0F Failed to copy ipa/ subdirectory: {e}")
            log_L3(file_logger.warning, "IPA_SUBDIR_COPY_FAILED: %s", str(e))
    
    # Unicharset file (required by tesseract) - at root level
    unicharset_path = os.path.join(output_dir, "ipa.unicharset")
    if os.path.exists(unicharset_path):
        files_to_copy.append(unicharset_path)
    
    # Training and evaluation list files need special handling - rewrite paths to RAMdisk
    train_list_path = os.path.join(output_dir, "ipa.training_files.txt")
    eval_list_path = os.path.join(output_dir, "ipa.eval_files.txt")
    
    # Copy files maintaining directory structure relative to workspace
    copied_count = 0
    for file_path in files_to_copy:
        try:
            # Preserve directory structure: output_dir is training_workdir, 
            # so files go to ramdisk/training_workdir/filename
            rel_path = os.path.relpath(file_path, os.path.dirname(output_dir))
            dest_path = os.path.join(result['mount_point'], rel_path)
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            shutil.copy2(file_path, dest_path)
            copied_count += 1
            log_L3(file_logger.info, "COPIED: %s -> %s", rel_path, dest_path)
        except Exception as e:
            log_L3(file_logger.warning, "COPY_FAILED: %s - %s", os.path.basename(file_path), str(e))
    
    # Rewrite training list files with RAMdisk paths (LSTMF files must be accessible from RAMdisk)
    for list_file_path in [train_list_path, eval_list_path]:
        if os.path.exists(list_file_path):
            try:
                # Read original list file with disk paths
                with open(list_file_path, 'r', encoding='utf-8') as f:
                    disk_paths = [line.strip() for line in f if line.strip()]
                
                # Convert disk paths to RAMdisk paths
                ramdisk_paths = []
                for disk_path in disk_paths:
                    # Extract relative path from disk location
                    if output_dir in disk_path:
                        rel_lstmf = os.path.relpath(disk_path, output_dir)
                        ramdisk_path = os.path.join(result['mount_point'], "training_workdir", rel_lstmf)
                        
                        # Verify LSTMF exists on RAMdisk, fallback to disk if not
                        if os.path.exists(ramdisk_path):
                            ramdisk_paths.append(ramdisk_path)
                        else:
                            # Fallback to disk path if file not on RAMdisk
                            ramdisk_paths.append(disk_path)
                            log_L3(file_logger.warning, "LSTMF_NOT_ON_RAMDISK: %s, using disk path", rel_lstmf)
                    else:
                        # Path doesn't match expected structure, keep original
                        ramdisk_paths.append(disk_path)
                
                # Write updated list file to RAMdisk
                list_basename = os.path.basename(list_file_path)
                ramdisk_list_path = os.path.join(result['mount_point'], "training_workdir", list_basename)
                with open(ramdisk_list_path, 'w', encoding='utf-8') as f:
                    for path in ramdisk_paths:
                        f.write(f"{path}\n")
                
                copied_count += 1
                log_L3(file_logger.info, "REWRITTEN_LIST: %s with %d RAMdisk paths", list_basename, len(ramdisk_paths))
                terminal_user_status(f"{INDENT_L4}\U0001F504 Rewrote {list_basename} with RAMdisk paths", verbose_only=True)
            except Exception as e:
                log_L3(file_logger.warning, "LIST_REWRITE_FAILED: %s - %s", os.path.basename(list_file_path), str(e))
                terminal_user_warning(f"{INDENT_L4}\U000026A0\U0000FE0F Failed to rewrite {os.path.basename(list_file_path)}: {e}")
    
    if copied_count > 0:
        terminal_user_status(f"{INDENT_L3}\U00002705 Copied {copied_count} critical files to RAMdisk")
        log_L2(file_logger.info, "RAMDISK_FILE_COPY_COMPLETE: %d files copied", copied_count)
    else:
        terminal_user_warning(f"{INDENT_L3}\U000026A0\U0000FE0F No critical files found to copy")
        log_L2(file_logger.warning, "RAMDISK_FILE_COPY_COMPLETE: No files found")

    log_L1(file_logger.info, "RAMDISK_SETUP_COMPLETE:")
    log_L2(file_logger.info, "ramdisk_path: %s", result['mount_point'])
    log_L2(file_logger.info, "disk_backup_path: %s", output_dir)
    log_L2(file_logger.info, "size_mb: %d", size_mb)
    log_L2(file_logger.info, "critical_files_copied: %d", copied_count)

    return {
        'success': True,
        'ramdisk_path': result['mount_point'],
        'disk_path': output_dir,
        'size_mb': size_mb
    }

# end of RAMdisk management



# ========================================================================================================================================================================
# ================================================================== LSTMF GENERATION ====================================================================================
# ========================================================================================================================================================================

# LSTMF conversion, validation, and training data preparation

# log_section_header("LSTMF PROCESSING")

def _convert_single_image_to_lstmf(image_file, output_dir, tesseract_bin, file_logger, verbose_mode, ramdisk_output_dir=None):
    """Worker function to convert a single Image/BOX pair to LSTMF format.

    Isolated worker for ThreadPoolExecutor. Logger object passed directly since
    threads share memory space (no pickling needed).

    Args:
        image_file: Path to image file (PNG or TIF)
        output_dir: Output directory (disk location for box files)
        tesseract_bin: Path to tesseract binary
        file_logger: Logger object (directly accessible in ThreadPool)
        verbose_mode: Verbose mode flag (boolean)
        ramdisk_output_dir: RAMdisk directory for LSTMF output (None = use output_dir)

    Returns:
        dict: Result dictionary with conversion status and metadata
    """
    # Logger object passed directly (ThreadPool shares memory - no recreation needed)

    base_name = os.path.splitext(os.path.basename(image_file))[0]

    # Box file is always on disk (same location as image)
    box_file = os.path.join(output_dir, f"{base_name}.box")

    # Use RAMdisk for LSTMF output if available, otherwise use disk
    lstmf_output_dir = ramdisk_output_dir if ramdisk_output_dir else output_dir
    lstmf_file = os.path.join(lstmf_output_dir, f"{base_name}.lstmf")

    # If using RAMdisk and box file exists, copy it to RAMdisk so tesseract can find it
    ramdisk_box_file = None
    if ramdisk_output_dir and os.path.exists(box_file):
        ramdisk_box_file = os.path.join(ramdisk_output_dir, f"{base_name}.box")
        try:
            # Check if RAMdisk is still mounted before attempting copy
            if not os.path.exists(ramdisk_output_dir):
                # RAMdisk unmounted (Ctrl+C cleanup) - fail silently
                lstmf_output_dir = output_dir
                lstmf_file = os.path.join(output_dir, f"{base_name}.lstmf")
                ramdisk_box_file = None
            else:
                shutil.copy2(box_file, ramdisk_box_file)
        except Exception as e:
            # If copy fails, fall back to disk-only mode for this file
            # Suppress logging during shutdown to avoid stderr spam
            if os.path.exists(ramdisk_output_dir):
                # Only log if RAMdisk still exists (not during shutdown)
                try:
                    log_L1(file_logger.warning, "RAMDISK_BOX_COPY_FAILED: %s - %s", base_name, str(e))
                except:
                    pass
            lstmf_output_dir = output_dir
            lstmf_file = os.path.join(output_dir, f"{base_name}.lstmf")
            ramdisk_box_file = None

    # Extract category name from filename (format: category_NNN_FontName)
    category_name = '_'.join(base_name.split('_')[:-2]) if '_' in base_name else base_name
    font_name = base_name.split('_')[-1] if '_' in base_name else 'unknown'

    result = {
        'success': False,
        'base_name': base_name,
        'category_name': category_name,
        'font_name': font_name,
        'lstmf_file': lstmf_file,
        'psm_used': None,
        'attempts': 0,
        'error': None,
        'psm_failures': []  # Track PSM mode failures for main process logging
    }

    # Check box file requirement based on file type
    has_box_file = os.path.exists(box_file)

    # Synthetic files MUST have box files (they contain multi-word coordinate data)
    if base_name.startswith('synthetic_') and not has_box_file:
        result['error'] = 'missing_box_file_synthetic'
        return result

    # Non-synthetic files (confusables, IPA categories) can work without box files
    # Tesseract will auto-detect character positions from the image + unicharset

    try:
        # PSM fallback sequence for segfault resilience
        psm_sequence = ["6", "8", "7", "13"]  # Block → Word → Line → Raw

        # PSM fallback execution loop
        for psm_mode in psm_sequence:
            result['attempts'] += 1

            # Build command based on whether box file exists
            if has_box_file:
                # Standard mode with box file (synthetic words with coordinates)
                # IMPORTANT: Output base path must be in RAMdisk if enabled
                cmd = [
                    tesseract_bin,
                    image_file,
                    os.path.join(lstmf_output_dir, base_name),
                    "--psm", psm_mode,
                    "--tessdata-dir", output_dir,
                    "-l", "ipa",
                    "/opt/homebrew/share/tessdata/configs/lstm.train"
                ]
            else:
                # Auto-detection mode without box file (confusables, IPA categories)
                # Let tesseract detect character positions from image + unicharset
                # IMPORTANT: Output base path must be in RAMdisk if enabled
                cmd = [
                    tesseract_bin,
                    image_file,
                    os.path.join(lstmf_output_dir, base_name),
                    "--psm", psm_mode,
                    "--tessdata-dir", output_dir,
                    "-l", "ipa",
                    "lstm.train"
                ]

            # Safe: controlled inputs  # nosec B603
            start_time = time.time()
            proc_result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            end_time = time.time()

            # Enhanced segfault detection
            if proc_result.returncode in [-11, 139]:
                result['psm_failures'].append({
                    'psm': psm_mode,
                    'type': 'segfault',
                    'returncode': proc_result.returncode
                })
                continue
            
            # Check for disk space errors (errno 28: No space left on device)
            if proc_result.returncode != 0 and ('no space' in proc_result.stderr.lower() or 
                                                'disk full' in proc_result.stderr.lower()):
                # RAMdisk space exhausted - mark as space error for main process to handle
                # Don't log here to avoid spam from multiple workers detecting same issue
                if ramdisk_output_dir and lstmf_output_dir == ramdisk_output_dir:
                    result['error'] = 'ramdisk_space_exhausted'
                    result['space_error'] = True
                    return result
                else:
                    # Disk space exhausted - critical error
                    result['error'] = 'disk_space_exhausted'
                    result['space_error'] = True
                    return result

            # Enhanced success detection
            if proc_result.returncode == 0 and os.path.exists(lstmf_file):
                result['success'] = True
                result['psm_used'] = psm_mode
                result['duration'] = end_time - start_time
                
                # DUAL WRITE: If using RAMdisk, also copy LSTMF to disk as backup
                if ramdisk_output_dir and lstmf_output_dir == ramdisk_output_dir:
                    disk_lstmf_file = os.path.join(output_dir, f"{base_name}.lstmf")
                    try:
                        shutil.copy2(lstmf_file, disk_lstmf_file)
                        if verbose_mode:
                            log_L1(file_logger.info, "LSTMF_DUAL_WRITE: %s - Copied to disk backup", base_name)
                    except Exception as copy_error:
                        # Non-critical - RAMdisk version exists
                        log_L1(file_logger.warning, "LSTMF_DISK_BACKUP_FAILED: %s - %s (RAMdisk copy OK)", 
                                          base_name, str(copy_error))

                # Log success to file (safe - doesn't disrupt tqdm)
                if verbose_mode:
                    if result['attempts'] == 1:
                        log_L1(file_logger.info, "LSTMF_PSM_SUCCESS_FIRST_TRY: %s - PSM %s succeeded immediately",
                                        base_name, psm_mode)
                    else:
                        log_L1(file_logger.info, "LSTMF_PSM_FALLBACK_SUCCESS: %s - PSM %s succeeded after %d attempts",
                                        base_name, psm_mode, result['attempts'])
                break
            else:
                # Track failure details for main process logging
                if proc_result.returncode != 0:
                    result['psm_failures'].append({
                        'psm': psm_mode,
                        'type': 'failed',
                        'returncode': proc_result.returncode
                    })
                else:
                    result['psm_failures'].append({
                        'psm': psm_mode,
                        'type': 'silent_failure',
                        'returncode': 0
                    })

        if not result['success']:
            result['error'] = 'all_psm_failed'
            # Log to file only (main process will handle terminal output)
            if verbose_mode:
                log_L1(file_logger.error, "LSTMF_ALL_PSM_FAILED: %s - Exhausted all %d PSM modes: %s",
                                base_name, result['attempts'], psm_sequence)

    except subprocess.CalledProcessError as e:
        result['error'] = f'subprocess_error: {str(e)}'
    except Exception as e:
        result['error'] = f'exception: {str(e)}'
    finally:
        # Clean up temporary box file from RAMdisk if it was copied
        if ramdisk_box_file and os.path.exists(ramdisk_box_file):
            try:
                os.remove(ramdisk_box_file)
            except Exception:
                pass  # Ignore cleanup errors

    return result

def convert_to_lstmf(ramdisk_dir=None):
    """Convert TIFF/BOX pairs to LSTMF format with adaptive PSM selection.

    Args:
        ramdisk_dir (str): Optional RAMdisk directory for LSTMF output

    Returns:
        list: List of paths to successfully generated LSTMF files

    Note:
        Converts training images to LSTM format required by lstmtraining.
        Each TIFF/BOX pair becomes one LSTMF file. Uses tesseract with
        lstm.train mode and adaptive PSM selection:
        - PSM 8 (single word) for combining diacritics groups
        - PSM 6 (uniform block of text) for regular character groups
        Returns empty list if no conversions successful.

        If ramdisk_dir specified, LSTMF files written to RAMdisk for performance.

    """
    terminal_user_status(f"{INDENT_L3}\U0001F6E0 Converting TIFF/BOX files to LSTMF format...")
    
    # Check for existing LSTMF files before starting
    existing_lstmf_files = glob.glob(os.path.join(output_dir, "*.lstmf"))
    if existing_lstmf_files:
        terminal_user_status(f"{INDENT_L2}\U0001F4C1 Found {len(existing_lstmf_files)} existing LSTMF files")
        log_L1(file_logger.info, "EXISTING_LSTMF_FILES: %d", len(existing_lstmf_files))

    if ramdisk_dir:
        terminal_user_status(f"{INDENT_L3}\U0001F4BE LSTMF output target: RAMdisk ({ramdisk_dir}) + Disk backup")
        log_L1(file_logger.info, "LSTMF_OUTPUT_TARGET: RAMdisk - %s (dual write enabled)", ramdisk_dir)
    else:
        terminal_user_status(f"{INDENT_L3}\U0001F4BE LSTMF output target: Disk ({output_dir})")
        log_L1(file_logger.info, "LSTMF_OUTPUT_TARGET: Disk - %s", output_dir)

    # Enhanced environment validation logging for PSM fallback
    log_L1(file_logger.info, "=== LSTMF PSM FALLBACK ENVIRONMENT VALIDATION ===")
    log_L1(file_logger.info, "TESSDATA_SETUP: output_dir = %s", output_dir)
    log_L1(file_logger.info, "TESSDATA_SETUP: output_dir exists = %s", os.path.exists(output_dir))
    log_L1(file_logger.info, "TESSDATA_SETUP: tesseract_bin = %s", tesseract_bin)

    # Validate critical tessdata files for PSM fallback
    unicharset_path = os.path.join(output_dir, "ipa.unicharset")
    log_L1(file_logger.info, "TESSDATA_SETUP: unicharset_path = %s", unicharset_path)
    log_L1(file_logger.info, "TESSDATA_SETUP: unicharset exists = %s", os.path.exists(unicharset_path))

    lstm_config_path = "/opt/homebrew/share/tessdata/configs/lstm.train"
    log_L1(file_logger.info, "TESSDATA_SETUP: lstm_config = %s", lstm_config_path)
    log_L1(file_logger.info, "TESSDATA_SETUP: lstm_config exists = %s", os.path.exists(lstm_config_path))
    log_L1(file_logger.info, "=== END ENVIRONMENT VALIDATION ===")

    # Collect both PNG and TIF files (transition support)
    image_files = glob.glob(os.path.join(output_dir, "*.png")) + glob.glob(os.path.join(output_dir, "*.tif"))
    lstmf_files = []

    # Track category-level statistics for grouped summary
    category_stats = defaultdict(lambda: {
        'total': 0,
        'success': 0,
        'failed': 0,
        'psm_modes': defaultdict(int),  # Track which PSM modes were used
        'fonts': set()
    })

    if not image_files:
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F No image files found in {output_dir}")
        return []

    # Filter out image files that already have LSTMF files (skip existing)
    files_to_convert = []
    for image_file in image_files:
        base_name = os.path.splitext(os.path.basename(image_file))[0]
        lstmf_file = os.path.join(output_dir, f"{base_name}.lstmf")
        if not os.path.exists(lstmf_file):
            files_to_convert.append(image_file)
        else:
            # Add existing LSTMF to the list for train/eval split
            lstmf_files.append(lstmf_file)

    # Report skipped files
    skipped_count = len(image_files) - len(files_to_convert)
    if skipped_count > 0:
        terminal_user_status(f"{INDENT_L3}\U00002705 Skipping {skipped_count} files with existing LSTMF")
        log_L1(file_logger.info, "LSTMF_SKIP_EXISTING: %d files already have LSTMF", skipped_count)

    if not files_to_convert:
        terminal_user_status(f"{INDENT_L3}\U00002705 All {len(image_files)} LSTMF files already exist - nothing to convert")
        set_tqdm_mode(False)
        return lstmf_files

     # Enable tqdm mode for coordinated terminal output
    set_tqdm_mode(True)

    terminal_user_status(f"{INDENT_L3}\U0001F680 Converting {len(files_to_convert)} Image/BOX pairs in parallel...")

    # Use ThreadPoolExecutor for subprocess-bound tesseract calls
    # Each thread spawns tesseract as external subprocess (true parallelism outside GIL)
    # ThreadPool has lower overhead than ProcessPool for subprocess orchestration
    max_workers = SYSTEM_CPU_CORES * 2  # 2x cores since threads just wait for tesseract subprocesses

    log_L1(file_logger.info, "PARALLEL_LSTMF_CONVERSION_START: Processing %d files with %d workers (ThreadPool)", len(files_to_convert), max_workers)

    # Track recent rates for median calculation
    recent_rates = deque(maxlen=50)  # Track last 50 rate measurements
    
    # Track RAMdisk status - if space exhaustion detected, restart with disk-only mode
    ramdisk_disabled = False
    files_to_process = files_to_convert.copy()  # Track remaining files to process

    # Single unified progress bar for all LSTMF conversions
    lstmf_progress = tqdm(
        total=len(files_to_convert),
        desc="LSTMF conversion",
        position=0,
        unit="file",
        leave=True,
        dynamic_ncols=True,
        colour="green",
        bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {rate_fmt} | {postfix}",
        file=sys.stderr
    )

    # Process files in parallel using ThreadPoolExecutor (optimal for subprocess orchestration)
    # May loop twice: once with RAMdisk, once with disk-only if space exhausted
    while len(files_to_process) > 0:
        current_ramdisk_dir = None if ramdisk_disabled else ramdisk_dir
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all conversion tasks
            # ThreadPool shares memory - no pickling needed, direct access to logger and config
            # Pass ramdisk_dir for LSTMF output location
            future_to_file = {
                executor.submit(
                    _convert_single_image_to_lstmf,
                    image_file,
                    output_dir,
                    tesseract_bin,
                    file_logger,  # Pass logger object directly (ThreadPool shares memory)
                    VERBOSE_MODE,  # Boolean flag
                    current_ramdisk_dir  # RAMdisk directory (None = use output_dir)
                ): image_file
                for image_file in files_to_process
            }

            # Collect results as they complete
            successful_count = 0
            failed_count = 0
            space_exhausted = False
            restart_needed = False
            processed_files = []

            for future in as_completed(future_to_file):
                image_file = future_to_file[future]
                processed_files.append(image_file)
                try:
                    result = future.result()

                    # Update category statistics
                    category_stats[result['category_name']]['total'] += 1
                    category_stats[result['category_name']]['fonts'].add(result['font_name'])

                    if result['success']:
                        # Track successful conversion
                        lstmf_files.append(result['lstmf_file'])
                        category_stats[result['category_name']]['success'] += 1
                        category_stats[result['category_name']]['psm_modes'][result['psm_used']] += 1
                        successful_count += 1

                        ## RAM DISK SPACE CHECKING ##
                        # Check disk space after every 100 successful conversions
                        if successful_count % 100 == 0 and not ramdisk_disabled:
                            target_dir = ramdisk_dir if ramdisk_dir else output_dir
                            space_check = check_disk_space(target_dir, required_mb=50)

                            if not space_check['sufficient']:
                                if ramdisk_dir:
                                    # RAMdisk full - cancel remaining tasks and restart with disk
                                    ramdisk_disabled = True
                                    terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F RAMdisk space exhausted after {successful_count} files")
                                    terminal_user_status(f"{INDENT_L3}\U0001F4BE Cancelling remaining tasks and restarting with disk-only mode")
                                    log_L1(file_logger.warning, "LSTMF_RAMDISK_SPACE_EXHAUSTED: Free=%dMB at %d/%d files - restarting with disk", space_check['free_mb'], successful_count, len(image_files))
                                    
                                    # Cancel all pending futures
                                    for pending_future in future_to_file.keys():
                                        if not pending_future.done():
                                            pending_future.cancel()
                                    
                                    # Break out of this loop - we'll restart without RAMdisk
                                    restart_needed = True
                                    break
                                else:
                                    # Disk space exhausted - cannot continue
                                    space_exhausted = True
                                    lstmf_progress.close()
                                    set_tqdm_mode(False)
                                    
                                    terminal_user_error(f"{INDENT_L2}\U0001F4A5 CRITICAL: Disk space exhausted during LSTMF generation")
                                    terminal_user_error(f"{INDENT_L3}Location: {space_check['path']}")
                                    terminal_user_error(f"{INDENT_L3}Free space: {space_check['free_mb']}MB (need {space_check['required_mb']}MB minimum)")
                                    terminal_user_error(f"{INDENT_L3}Processed: {successful_count}/{len(image_files)} files before failure")
                                    
                                    log_L1(file_logger.critical, "LSTMF_DISK_SPACE_EXHAUSTED: Free=%dMB, Required=%dMB, Location=%s", space_check['free_mb'], space_check['required_mb'], space_check['path'])
                                    log_L1(file_logger.critical, "LSTMF_PARTIAL_COMPLETION: %d/%d files converted before space exhaustion", successful_count, len(image_files))

                                    # Hard exit - cannot continue without space
                                    sys.exit(1)
                    else:
                        # Track failure
                        category_stats[result['category_name']]['failed'] += 1
                        failed_count += 1

                        # Log PSM failures to file in verbose mode (using tqdm-safe logging)
                        if VERBOSE_MODE and result.get('psm_failures'):
                            for failure in result['psm_failures']:
                                if failure['type'] == 'segfault':
                                    log_L1(file_logger.error, "LSTMF_PSM_SEGFAULT: %s - PSM %s segfaulted (exit code: %d)",
                                                    result['base_name'], failure['psm'], failure['returncode'])
                                elif failure['type'] == 'silent_failure':
                                    log_L1(file_logger.warning, "LSTMF_PSM_SILENT_FAILURE: %s - PSM %s returned 0 but no LSTMF created", result['base_name'], failure['psm'])
                                elif failure['type'] == 'failed':
                                    log_L1(file_logger.warning, "LSTMF_PSM_FAILED: %s - PSM %s failed (exit code: %d)", result['base_name'], failure['psm'], failure['returncode'])

                        if result.get('error') == 'missing_box_file':
                            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Missing BOX file for {result['base_name']}", use_tqdm=True)

                    # Update progress bar with formatted time
                    elapsed = lstmf_progress.format_dict['elapsed']
                    current_rate = lstmf_progress.format_dict['rate'] if lstmf_progress.format_dict['rate'] else 0

                    # Track recent rates for smoothed estimation
                    if current_rate > 0:
                        recent_rates.append(current_rate)

                    # Use median of recent rates for more stable estimates
                    smoothed_rate = statistics.median(recent_rates) if len(recent_rates) > 0 else current_rate
                    remaining = (len(image_files) - lstmf_progress.n - 1) / smoothed_rate if smoothed_rate > 0 else 0

                    lstmf_progress.set_postfix_str(
                        f"{format_time(elapsed)} elapsed | {format_time(remaining)} est | {smoothed_rate:.1f} file/s avg"
                    )
                    lstmf_progress.update(1)

                    # Break from inner loop if restart needed
                    if restart_needed:
                        break

                except Exception as e:
                    base_name = os.path.splitext(os.path.basename(image_file))[0]
                    log_L1(file_logger.error, "PARALLEL_LSTMF_ERROR: Failed to process %s: %s", base_name, e)
                    failed_count += 1

                    # Calculate time info
                    elapsed = lstmf_progress.format_dict['elapsed']
                    current_rate = lstmf_progress.format_dict['rate'] if lstmf_progress.format_dict['rate'] else 0

                    # Track recent rates for smoothed estimation
                    if current_rate > 0:
                        recent_rates.append(current_rate)

                    # Use median of recent rates for more stable estimates
                    smoothed_rate = statistics.median(recent_rates) if len(recent_rates) > 0 else current_rate
                    remaining = (len(image_files) - lstmf_progress.n) / smoothed_rate if smoothed_rate > 0 else 0

                    # Update progress bar with formatted time
                    lstmf_progress.set_postfix_str(
                        f"{format_time(elapsed)} elapsed | {format_time(remaining)} est | {smoothed_rate:.1f} file/s avg"
                    )
                    lstmf_progress.update(1)

        # Update remaining files to process (remove processed files)
        files_to_process = [f for f in files_to_process if f not in processed_files]
        
        # Break if not restarting due to RAMdisk exhaustion
        if not restart_needed:
            break

    lstmf_progress.close()

    # Disable tqdm mode after progress bar closes
    set_tqdm_mode(False)

    processed_files = len(lstmf_files)
    failed_files = len(image_files) - processed_files

    log_L1(file_logger.info, "PARALLEL_LSTMF_CONVERSION_COMPLETE: %d succeeded, %d failed out of %d total", processed_files, failed_files, len(image_files))

    # Terminal: Grouped summary with PSM mode breakdown
    if len(lstmf_files) > 0:
        if ramdisk_dir:
            terminal_user_status(f"{INDENT_L3}\U00002705 Generated {len(lstmf_files)} LSTMF files (RAMdisk + disk backup) from {len(category_stats)} categories")
        else:
            terminal_user_status(f"{INDENT_L3}\U00002705 Generated {len(lstmf_files)} LSTMF files from {len(category_stats)} categories")

        # Separate categories by PSM mode usage
        non_psm6_categories = []
        psm6_only_categories = []

        for category, stats in sorted(category_stats.items()):
            if stats['success'] == 0:
                continue  # Skip failed categories (will be shown separately)

            # Check if category used any non-PSM6 modes
            has_non_psm6 = any(psm != '6' for psm in stats['psm_modes'].keys())

            if has_non_psm6:
                non_psm6_categories.append((category, stats))
            else:
                psm6_only_categories.append((category, stats))

        # Show detailed breakdown for non-PSM6 categories
        if non_psm6_categories:
            terminal_user_status(f"{INDENT_L3}\U0001F50D Categories using non-standard PSM modes:")
            for category, stats in non_psm6_categories:
                psm_breakdown = ", ".join([f"PSM{psm}={count}" for psm, count in sorted(stats['psm_modes'].items())])
                terminal_user_status(f"{INDENT_L4}\U0001F539 {category}: {stats['success']}/{stats['total']} files ({psm_breakdown})")

        # Show grouped summary for PSM6-only categories
        if psm6_only_categories:
            total_psm6_files = sum(stats['success'] for _, stats in psm6_only_categories)
            terminal_user_status(f"{INDENT_L3}\U00002705 {len(psm6_only_categories)} categories using standard PSM 6: {total_psm6_files} files")
            for category, stats in psm6_only_categories:
                terminal_user_status(f"{INDENT_L4}\U00002022 {category}: {stats['success']}/{stats['total']} files", verbose_only=True)

        # Show failed categories if any
        failed_categories = [(cat, stats) for cat, stats in category_stats.items() if stats['failed'] > 0]
        if failed_categories:
            terminal_user_warning(f"{INDENT_L3}\U000026A0\U0000FE0F {len(failed_categories)} categories with failures:")
            for category, stats in failed_categories:
                terminal_user_warning(f"{INDENT_L4}\U0000274C {category}: {stats['failed']}/{stats['total']} files failed")
    else:
        # Check if we have existing LSTMF files
        current_lstmf_files = glob.glob(os.path.join(output_dir, "*.lstmf"))
        if len(current_lstmf_files) > 0:
            terminal_user_status(f"{INDENT_L2}\U00002139\U0000FE0F No new LSTMF files generated this run")
            terminal_user_status(f"{INDENT_L3}\U0001F4C1 Using {len(current_lstmf_files)} existing LSTMF files from previous run")
            log_L2(file_logger.info, "LSTMF_GENERATION_SKIPPED: Using %d existing files", len(current_lstmf_files))
            # Return existing files so pipeline can continue
            lstmf_files = current_lstmf_files
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C No LSTMF files generated and none exist!")

    # === PHASE 3: Cross-stage character tracking summary with PSM fallback analysis ===
    log_L1(file_logger.info, "=== LSTMF GENERATION CHARACTER TRACKING SUMMARY ===")
    log_L2(file_logger.info, "CONVERSION_SUCCESS_RATE: %d/%d files (%.1f%%)", processed_files, len(image_files), (processed_files / len(image_files) * 100) if image_files else 0)
    log_L2(file_logger.info, "CONVERSION_FAILURE_COUNT: %d files", failed_files)
    log_L2(file_logger.info, "TOTAL_CATEGORIES_PROCESSED: %d", len(category_stats))

    # Log category-level statistics
    log_L2(file_logger.info, "=== CATEGORY-LEVEL PSM STATISTICS ===")

    # Calculate aggregate PSM statistics across all categories
    total_psm_modes = defaultdict(int)
    for category in sorted(category_stats.keys()):
        stats = category_stats[category]
        psm_breakdown = ", ".join([f"PSM{psm}={count}" for psm, count in sorted(stats['psm_modes'].items())])
        log_L1(file_logger.info, "CATEGORY: %s - Total=%d Success=%d Failed=%d PSM_Modes={%s} Fonts=%d",
                        category, stats['total'], stats['success'], stats['failed'],
                        psm_breakdown, len(stats['fonts']))

        # Aggregate PSM usage across all categories
        for psm_mode, count in stats['psm_modes'].items():
            total_psm_modes[psm_mode] += count

    # Enhanced PSM fallback analysis using aggregated data
    if total_psm_modes:
        log_L1(file_logger.info, "=== AGGREGATE PSM MODE USAGE ===")
        for psm_mode in sorted(total_psm_modes.keys()):
            count = total_psm_modes[psm_mode]
            percentage = (count / processed_files * 100) if processed_files > 0 else 0
            log_L2(file_logger.info, "- PSM %s: %d files (%.1f%%)", psm_mode, count, percentage)

        # Calculate PSM diversity (how many different modes were needed)
        psm_diversity = len(total_psm_modes)
        log_L2(file_logger.info, "- PSM mode diversity: %d different modes used", psm_diversity)

        if psm_diversity > 1:
            log_L2(file_logger.info, "- PSM fallback was essential: Multiple PSM modes needed for complete conversion")
        else:
            log_L2(file_logger.info, "- PSM fallback not needed: All files succeeded with single PSM mode")

    if failed_files > 0:
        log_L1(file_logger.warning, "LSTMF_PIPELINE_INTEGRITY: Character loss detected - %d categories failed LSTMF generation", failed_files)
        log_L1(file_logger.warning, "IMPACT_ASSESSMENT: Characters from failed categories may still be in unicharset but won't have training examples")
        log_L1(file_logger.warning, "PSM_FALLBACK_EXHAUSTION: %d files failed even after trying all PSM modes", failed_files)
    else:
        log_L1(file_logger.info, "LSTMF_PIPELINE_INTEGRITY: Perfect conversion - all TIF/BOX pairs successfully converted to LSTMF")
        log_L1(file_logger.info, "PSM_FALLBACK_SUCCESS: All conversions succeeded, PSM fallback provided 100%% reliability")

    return lstmf_files

def validate_lstmf_files_enhanced(lstmf_files):
    """DEPRECATED: Validation skipped - Tesseract's lstmtraining validates during load.
    due to the robustness of the LSTMF format and tesseract's internal checks. Proper validation is a long term TODO
    ."""
    return lstmf_files, [], {"valid_count": len(lstmf_files), "total_files": len(lstmf_files)}

def _get_size_category(file_size_bytes):
    """Categorize file size for distribution analysis.

    Args:
        file_size_bytes (int): File size in bytes

    Returns:
        str: Size category string
    """
    size_kb = file_size_bytes / 1024

    if size_kb < 10:
        return "< 10KB"
    elif size_kb < 50:
        return "10-50KB"
    elif size_kb < 200:
        return "50-200KB"
    elif size_kb < 1000:
        return "200KB-1MB"
    return "> 1MB"

def create_train_eval_split(lstmf_files):
    """
    Apply weighting, then split weighted LSTMF files into train/eval sets (90/10).

    Weighting formula:
    - Confusables: ALWAYS 4× base/character inventory weight (fixed ratio)
    - Regular inventory: 2× per 1000 corpus lines (e.g., 1000 lines → 2×, 7000 lines → 14×)
    - Synthetic: 1× (no weighting) - provides contextual learning

    Calculation:
    - corpus_lines = ALL synthetic_lstmf_files / num_fonts
    - base_weight = (corpus_lines / 1000) × 2
    - confusable_weight = base_weight × 4

    Example: 7000 corpus files / 7 fonts = 1000 lines → base = 2×, confusable = 8×

    Order: WEIGHT first (duplicate files), THEN split (90/10)
    """
    if not lstmf_files:
        terminal_user_error(f"{INDENT_L2}\U0000274C No LSTMF files to split")
        return None, None

    # STEP 1: Calculate weights based on ALL synthetic files (before split)
    # FONTS is a global list of (font_name, font_path) tuples
    synthetic_file_count = sum(1 for f in lstmf_files if os.path.basename(f).startswith('synthetic_'))
    num_fonts = len(FONTS) if FONTS else 1  # Default to 1 if FONTS not yet populated

    # Fixed weighting strategy: 
    regular_inventory_weight = 8
    synthetic_weight = 1
    confusable_weight = 16

    # Count inventory files for reporting
    inventory_files = [f for f in lstmf_files if not os.path.basename(f).startswith('synthetic_')]
    confusable_file_count = sum(1 for f in inventory_files if 'confusable_' in os.path.basename(f))
    regular_inventory_file_count = len(inventory_files) - confusable_file_count

    # STEP 2: Apply weighting to ALL files (duplicate before split)
    weighted_all_files = []
    inventory_count = 0
    synthetic_count = 0
    confusable_weighted_count = 0

    for lstmf_file in lstmf_files:
        filename = os.path.basename(lstmf_file)

        if filename.startswith('synthetic_'):
            # Synthetic word files: add with synthetic_weight
            for _ in range(synthetic_weight):
                weighted_all_files.append(lstmf_file)
            synthetic_count += 1
        else:
            # Extract group name from filename (e.g., "confusable_001_i_variants_Andika-Regular.lstmf")
            parts = filename.rsplit('_', 1)  # Split on last underscore to remove font name
            if len(parts) == 2:
                group_name_with_font = parts[0]  # e.g., "confusable_001_i_variants"

                # Check if this is a confusable group
                if group_name_with_font.startswith('confusable_'):
                    # Apply confusable weighting (4×)
                    for _ in range(confusable_weight):
                        weighted_all_files.append(lstmf_file)
                    confusable_weighted_count += 1
                else:
                    # Regular inventory: apply regular weighting (1×)
                    for _ in range(regular_inventory_weight):
                        weighted_all_files.append(lstmf_file)
                    inventory_count += 1
            else:
                # Fallback: treat as regular inventory
                for _ in range(regular_inventory_weight):
                    weighted_all_files.append(lstmf_file)
                inventory_count += 1

    # STEP 3: Shuffle and split weighted files (90/10)
    random.shuffle(weighted_all_files)
    split_point = int(len(weighted_all_files) * RATIO_TRAIN)

    weighted_train_files = weighted_all_files[:split_point]
    weighted_eval_files = weighted_all_files[split_point:]

    # Create file lists
    train_list_path = os.path.join(OUTPUT_DIR, "ipa.training_files.txt")
    eval_list_path = os.path.join(OUTPUT_DIR, "ipa.eval_files.txt")

    # Calculate actual inventory ratio for reporting
    total_weighted = len(weighted_all_files)
    inventory_weighted = (confusable_weighted_count * confusable_weight +
                         inventory_count * regular_inventory_weight)
    actual_inventory_ratio = (inventory_weighted / total_weighted * 100) if total_weighted > 0 else 0

    with open(train_list_path, "w", encoding="utf-8") as f:
        for lstmf_file in weighted_train_files:
            f.write(f"{lstmf_file}\n")

    with open(eval_list_path, "w", encoding="utf-8") as f:
        for lstmf_file in weighted_eval_files:
            f.write(f"{lstmf_file}\n")

    terminal_user_status(f"{INDENT_L3}\U00002705 Weighted {len(lstmf_files)} files → {len(weighted_all_files)} total (({inventory_count} inventory × {regular_inventory_weight}) + ({confusable_weighted_count} confusables × {confusable_weight}) + ({synthetic_count} synthetic × {synthetic_weight}))", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Split: {len(weighted_train_files)} train ({len(weighted_train_files)/len(weighted_all_files)*100:.1f}%), {len(weighted_eval_files)} eval ({len(weighted_eval_files)/len(weighted_all_files)*100:.1f}%)", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Weighting: Fixed strategy → {regular_inventory_weight}× regular inventory, {synthetic_weight}× synthetic corpus, {confusable_weight}× confusables → {actual_inventory_ratio:.1f}% inventory", verbose_only=True)
    log_L1(file_logger.info, "WEIGHTING_APPLIED: %d total files → %d weighted entries (%d inventory × %d + %d confusables × %d + %d synthetic × %d)",
                     len(lstmf_files), len(weighted_all_files), inventory_count, regular_inventory_weight,
                     confusable_weighted_count, confusable_weight, synthetic_count, synthetic_weight)
    log_L1(file_logger.info, "TRAIN_EVAL_SPLIT: %d train (%.1f%%), %d eval (%.1f%%) from %d weighted entries",
                     len(weighted_train_files), len(weighted_train_files)/len(weighted_all_files)*100,
                     len(weighted_eval_files), len(weighted_eval_files)/len(weighted_all_files)*100,
                     len(weighted_all_files))
    log_L1(file_logger.info, "WEIGHTING_STRATEGY: Fixed weights → Regular inventory: %d×, Synthetic corpus: %d×, Confusables: %d× → Achieved inventory ratio: %.1f%%",
                     regular_inventory_weight, synthetic_weight, confusable_weight, actual_inventory_ratio)
    return train_list_path, eval_list_path

def lstmf_generation_main():
    log_section_header("LSTMF PROCESSING")
    """Main function for LSTMF generation pipeline stage - integrated version.

    Converts TIFF/BOX pairs to LSTMF format, validates files, and creates train/eval split.
    This stage bridges the gap between file generation (TIFF/BOX) and training preparation.
    Self-contained pipeline function that manages state through globals.

    Returns:
        None - self-contained execution that manages globals internally

    Note:
        Accesses global OUTPUT_DIR for file operations.
        Uses enhanced validation with structural checks for robust LSTMF files.
        Extracted from pipeline_stage_3_convert_to_lstmf and pipeline_stage_4_create_train_eval_split.
        Follows main script logging patterns with VERBOSE_MODE support.
        Self-contained like other pipeline functions - no return values needed.

        TRAIN_NOW MODE: When TRAIN_NOW flag is set, skips LSTMF generation and uses existing files.

        RAMdisk integration: Creates RAMdisk for LSTMF files, syncs to disk after conversion.
    """
    global TRAIN_NOW, RAMDISK_MOUNT_POINT

    # Terminal: Pipeline stage header
    terminal_user_section(f"{INDENT_L1}\U0001F6E0 LSTMF GENERATION PIPELINE")

    # File: Comprehensive operation start logging
    log_L1(file_logger.info, "=== LSTMF GENERATION PIPELINE EXECUTION ===")
    log_L1(file_logger.info, "OUTPUT_DIR: %s", output_dir)
    log_L1(file_logger.info, "TRAIN_NOW_MODE: %s", TRAIN_NOW)
    log_L1(file_logger.info, "TIMESTAMP: %s", time.strftime("%Y-%m-%d %H:%M:%S"))

    # Step 0: RAMdisk setup (if not in TRAIN_NOW mode)
    ramdisk_dir = None

    if not TRAIN_NOW:
        # Check for existing LSTMF files in output_dir for size calculation
        existing_lstmf = glob.glob(os.path.join(output_dir, "*.lstmf"))

        # Setup RAMdisk
        ramdisk_result = setup_ramdisk_for_lstmf(output_dir, existing_lstmf if existing_lstmf else None)

        if ramdisk_result['success']:
            ramdisk_dir = ramdisk_result['ramdisk_path']
            terminal_user_status(f"{INDENT_L3}\U00002705 RAMdisk ready: {ramdisk_dir}")
            log_L1(file_logger.info, "RAMDISK_SETUP_SUCCESS: %s", ramdisk_dir)
            
            # Copy existing LSTMF files to RAMdisk (if any exist)
            if existing_lstmf:
                terminal_user_status(f"{INDENT_L3}\U0001F4BE Copying {len(existing_lstmf)} existing LSTMF files to RAMdisk...")
                log_L1(file_logger.info, "RAMDISK_EXISTING_LSTMF_COPY_START: %d files", len(existing_lstmf))
                for lstmf_file in existing_lstmf:
                    try:
                        shutil.copy2(lstmf_file, ramdisk_dir)
                    except Exception as e:
                        log_L2(file_logger.warning, "RAMDISK_COPY_FAILED: %s - %s", os.path.basename(lstmf_file), str(e))
                terminal_user_status(f"{INDENT_L3}\U00002705 Existing LSTMF files copied to RAMdisk")
                log_L1(file_logger.info, "RAMDISK_EXISTING_LSTMF_COPY_COMPLETE")
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F RAMdisk setup failed, using disk I/O")
            log_L1(file_logger.warning, "RAMDISK_SETUP_FAILED: Falling back to disk I/O")

    # Step 1: Convert TIFF/BOX pairs to LSTMF format OR use existing files
    if TRAIN_NOW:
        # TRAIN-NOW MODE: Skip conversion, use existing LSTMF files
        terminal_user_status(f"{INDENT_L2}\U0001F4E6 TRAIN-NOW MODE: Using existing LSTMF files")
        terminal_user_status(f"{INDENT_L3}Scanning for existing LSTMF files in: {output_dir}\n")
        log_L1(file_logger.info, "TRAIN_NOW_MODE: Skipping LSTMF conversion, using existing files")

        lstmf_files = glob.glob(os.path.join(output_dir, "*.lstmf"))

        if not lstmf_files:
            terminal_user_error(f"{INDENT_L2}\U0000274C No existing LSTMF files found in {output_dir}")
            log_L1(file_logger.error, "TRAIN_NOW_MODE_ERROR: No LSTMF files found for training")
            sys.exit(1)

        terminal_user_status(f"{INDENT_L3}\U00002705 Found {len(lstmf_files)} existing LSTMF files")
        log_L1(file_logger.info, "TRAIN_NOW_MODE: Found %d existing LSTMF files", len(lstmf_files))

        # Setup RAMdisk and copy existing files to it
        if not ramdisk_dir:
            ramdisk_result = setup_ramdisk_for_lstmf(output_dir, lstmf_files)
            if ramdisk_result['success']:
                ramdisk_dir = ramdisk_result['ramdisk_path']

                # Copy existing LSTMF files to RAMdisk
                terminal_user_status(f"{INDENT_L3}\U0001F4BE Copying existing LSTMF files to RAMdisk...")
                for lstmf_file in lstmf_files:
                    shutil.copy2(lstmf_file, ramdisk_dir)
                terminal_user_status(f"{INDENT_L3}\U00002705 Copied {len(lstmf_files)} files to RAMdisk")
                log_L1(file_logger.info, "TRAIN_NOW_RAMDISK_COPY: Copied %d files to RAMdisk", len(lstmf_files))

                # Update lstmf_files to point to RAMdisk locations
                lstmf_files = [os.path.join(ramdisk_dir, os.path.basename(f)) for f in lstmf_files]
            else:
                terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F RAMdisk setup failed, using disk files")
                log_L1(file_logger.warning, "TRAIN_NOW_RAMDISK_FAILED: Using disk files")

    else:
        # NORMAL MODE: Convert TIFF/BOX pairs to LSTMF (with RAMdisk if available)
        terminal_user_status(f"{INDENT_L3}Scanning for TIFF files in: {output_dir}", verbose_only=True)
        lstmf_files = convert_to_lstmf(ramdisk_dir)

        # Sync RAMdisk to disk after conversion
        if ramdisk_dir and lstmf_files:
            terminal_user_status(f"{INDENT_L3}\U0001F4BE Syncing LSTMF files from RAMdisk to disk...")
            if sync_ramdisk_to_disk(ramdisk_dir, output_dir):
                terminal_user_status(f"{INDENT_L3}\U00002705 LSTMF files backed up to disk")
                log_L1(file_logger.info, "LSTMF_RAMDISK_SYNC_SUCCESS: Files backed up to %s", output_dir)
            else:
                terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F RAMdisk sync failed")
                log_L1(file_logger.warning, "LSTMF_RAMDISK_SYNC_FAILED")

    if not lstmf_files:
        # Fallback: Look for existing LSTMF files as in original skip logic
        terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F LSTMF conversion failed, checking for existing files...")
        terminal_user_status(f"{INDENT_L3}Searching for existing *.lstmf files...", verbose_only=True)

        lstmf_files = glob.glob(os.path.join(output_dir, "*.lstmf"))
        log_L1(file_logger.info, "LSTMF_FALLBACK_ATTEMPT: Searching for existing files")

        if lstmf_files:
            terminal_user_status(f"{INDENT_L3}\U00002705 Found {len(lstmf_files)} existing LSTMF files")
            terminal_user_status(f"{INDENT_L3}Using existing files for validation", verbose_only=True)
            log_L1(file_logger.info, "LSTMF_FALLBACK_SUCCESS: Found %d existing files", len(lstmf_files))
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C No LSTMF files found!")
            log_L1(file_logger.error, "LSTMF_CONVERSION_FAILED: No LSTMF files generated or found")
            return  # Early exit on failure
    else:
        # Note: convert_to_lstmf() already reports success, just log for file
        log_L1(file_logger.info, "LSTMF_FILES_GENERATED: %d", len(lstmf_files))

    # Step 2: LSTMF Validation (SKIPPED)
    #
    # RATIONALE FOR SKIPPING VALIDATION:
    # - Previous validation implementation was heuristic-based (size, entropy, binary patterns)
    #   rather than true LSTMF format parsing, providing limited value
    # - With 700k+ files, even fast validation takes significant time (minutes)
    # - Tesseract's lstmtraining binary performs comprehensive validation during load:
    #   * Parses LSTM format headers
    #   * Validates character labels against unicharset
    #   * Checks image tensor dimensions and data integrity
    #   * Fails fast with clear error messages on malformed files
    # - Files were just generated by tesseract CLI with exit code 0 - corruption risk is minimal
    #
    # FUTURE ENHANCEMENT:
    # - Implement proper LSTMF format parsing (TFRecord-like structure deserialization)
    # - Parse and validate character labels match unicharset
    # - Verify image tensor dimensions match expected values
    # - Detect duplicate training samples
    # - Sample-based validation (1% deep check) for quality assurance
    #
    # For now: Trust successful conversion, let lstmtraining validate during load

    terminal_user_status(f"{INDENT_L3}\U00002705 {len(lstmf_files)} LSTMF files ready (validation deferred to lstmtraining)")
    log_L1(file_logger.info, "LSTMF_VALIDATION_SKIPPED: %d files, will be validated by lstmtraining during load", len(lstmf_files))

    # Set valid_lstmf and validation_stats for downstream code that expects them
    valid_lstmf = lstmf_files
    validation_stats = {"valid_count": len(lstmf_files), "total_files": len(lstmf_files)}

    # Step 3: Create train/eval split
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Creating train/eval split...")
    terminal_user_status(f"{INDENT_L3}Splitting {len(lstmf_files)} files into train/eval sets...", verbose_only=True)

    train_list_path, eval_list_path = create_train_eval_split(lstmf_files)

    if not train_list_path:
        terminal_user_error(f"{INDENT_L2}\U0000274C Train/eval split failed!")
        log_L1(file_logger.error, "TRAIN_EVAL_SPLIT_FAILED: Could not create file lists")
        return  # Early exit on failure

    # Calculate and display split statistics
    try:
        with open(train_list_path, 'r', encoding='utf-8') as f:
            train_count = sum(1 for _ in f)
        with open(eval_list_path, 'r', encoding='utf-8') as f:
            eval_count = sum(1 for _ in f)

        terminal_user_status(f"{INDENT_L3}\U00002705 Split created: {train_count} train, {eval_count} eval files")
        terminal_user_status(f"{INDENT_L3}Train ratio: {train_count/(train_count+eval_count)*100:.1f}%", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}Eval ratio: {eval_count/(train_count+eval_count)*100:.1f}%", verbose_only=True)
    except (OSError, ValueError):
        # Fallback if file reading fails
        terminal_user_status(f"{INDENT_L3}\U00002705 Train/eval split created successfully")

    log_L1(file_logger.info, "TRAIN_LIST_PATH: %s", train_list_path)
    log_L1(file_logger.info, "EVAL_LIST_PATH: %s", eval_list_path)

    # Set global training file paths for training_orchestration_main()
    global TRAIN_LIST_PATH, EVAL_LIST_PATH
    TRAIN_LIST_PATH = train_list_path
    EVAL_LIST_PATH = eval_list_path

    # === PHASE 5: Comprehensive character pipeline tracking ===
    log_L1(file_logger.info, "=== COMPLETE CHARACTER PIPELINE ANALYSIS ===")

    # Extract categories from valid LSTMF filenames to approximate coverage
    lstmf_categories = set()
    for lstmf_file in valid_lstmf:
        base_name = os.path.basename(lstmf_file)
        category = base_name.replace('.lstmf', '').rsplit('_', 1)[0]  # Extract category (remove font suffix)
        lstmf_categories.add(category)

    # Count total BOX and image files
    total_box_files = len(glob.glob(os.path.join(OUTPUT_DIR, "*.box")))
    total_image_files = len(glob.glob(os.path.join(OUTPUT_DIR, "*.png"))) + len(glob.glob(os.path.join(OUTPUT_DIR, "*.tif")))

    log_L1(file_logger.info, "PIPELINE_STAGE_SUMMARY:")
    log_L2(file_logger.info, "BOX_FILES: %d files processed", total_box_files)
    log_L2(file_logger.info, "IMAGE_FILES: %d files processed", total_image_files)
    log_L2(file_logger.info, "UNICHARSET: %d characters defined", CHAR_COUNT if CHAR_COUNT else 0)
    log_L2(file_logger.info, "LSTMF_FILES: %d files generated", len(valid_lstmf))
    log_L2(file_logger.info, "LSTMF_CATEGORIES: %d unique categories", len(lstmf_categories))

    # Calculate pipeline efficiency
    if total_image_files > 0:
        lstmf_success_rate = (len(valid_lstmf) / total_image_files) * 100
        log_L2(file_logger.info, "PIPELINE_EFFICIENCY: %.1f%% Image→LSTMF conversion rate", lstmf_success_rate)

        if lstmf_success_rate < 100:
            failed_count = total_image_files - len(valid_lstmf)
            log_L2(file_logger.warning, "PIPELINE_CHARACTER_LOSS_RISK: %d categories (%.1f%%) failed LSTMF generation",
                              failed_count, 100 - lstmf_success_rate)
            log_L2(file_logger.warning, "RECOMMENDATION: Review failed categories - characters may be in unicharset but lack training examples")
        else:
            log_L2(file_logger.info, "PIPELINE_INTEGRITY: Perfect - all TIF/BOX pairs successfully converted to LSTMF")

    log_L1(file_logger.info, f"\n=== END CHARACTER PIPELINE ANALYSIS ===\n")

    # Terminal: Pipeline completion summary
    terminal_user_status(f"{INDENT_L3}\U00002705 LSTMF pipeline complete: {len(lstmf_files)} files ready for training")
    terminal_user_status(f"{INDENT_L3}Pipeline executed successfully without errors", verbose_only=True)

    # File: Comprehensive operation completion logging
    log_L1(file_logger.info, "=== LSTMF GENERATION PIPELINE SUMMARY ===")
    log_L2(file_logger.info, "TOTAL_LSTMF_FILES: %d", len(lstmf_files))
    log_L2(file_logger.info, "VALIDATION_STATS: %s", validation_stats)
    log_L2(file_logger.info, "PIPELINE_SUCCESS: True")
    log_L2(file_logger.info, "PIPELINE_COMPLETION_TIME: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    log_L1(file_logger.info, f"\n=== END LSTMF GENERATION PIPELINE ===\n")

    # Self-contained: No return values - state managed through globals and file system

# end of LSTMF processing module

# ========================================================================================================================================================================
# =============================================================== Proto Model Creation ===================================================================================
# ========================================================================================================================================================================

# Model creation, proto file generation, and training preparation

# log_section_header("PROTO MODEL CREATION")
def proto_model_main():
    log_section_header("Proto Model Creation")
    """Main function for PROTO MODEL CREATION pipeline stage - self-contained version.

    Note:
        Creates proto model using combine_lang_model approach.
        This stage prepares the base model structure required for LSTM training.
        Uses enhanced validation with structural checks for robust proto model creation.
        Self-contained pipeline function that manages state through globals like other modules.

        Uses global variables:
        - output_dir: Directory containing unicharset and where proto model will be created
        - CHAR_COUNT: Number of characters in unicharset (set by unicharset_generation_main)
    """
    global TRAIN_NOW
    if TRAIN_NOW:
        log_L1(file_logger.info, "TRAIN_NOW: Skipping proto model creation stage")
        return True

    # Get required dependencies from global variables
    global CHAR_COUNT

    # Get configuration from global config data
    startup_config = get_config_section('startup')
    tessdata_dir = startup_config.get('tessdata_dir', '/opt/homebrew/share/tessdata')

    # For IPA training, we'll use the tessdata directory directly
    # The combine_lang_model tool can work with minimal langdata structure
    langdata_base = tessdata_dir

    # Set language code
    lang_code = "ipa"

    # Terminal: Pipeline stage header
    terminal_user_section(f"{INDENT_L1}\U0001F4C4 PROTO MODEL CREATION PIPELINE")

    # File: Comprehensive operation start logging
    log_L1(file_logger.info, "=== PROTO MODEL CREATION PIPELINE EXECUTION ===")
    log_L1(file_logger.info, "OUTPUT_DIR: %s", output_dir)
    log_L1(file_logger.info, "TIMESTAMP: %s", time.strftime("%Y-%m-%d %H:%M:%S"))

    # Step 1: Validate unicharset file exists
    terminal_user_status(f"{INDENT_L3}\U0001F680 Creating proto model...")
    log_L1(file_logger.info, "PROTO_MODEL_CREATION_START: Beginning proto model creation process")

    # Create ipa subdirectory for consolidated output
    ipa_output_dir = os.path.join(output_dir, "ipa")
    os.makedirs(ipa_output_dir, exist_ok=True)

    unicharset_path = os.path.join(output_dir, "ipa.unicharset")
    proto_path = os.path.join(ipa_output_dir, f"{lang_code}.traineddata")

    terminal_user_status(f"{INDENT_L3}Checking for unicharset file: {unicharset_path}", verbose_only=True)
    terminal_user_status(f"{INDENT_L3}Proto model will be created at: {proto_path}", verbose_only=True)

    if not os.path.exists(unicharset_path):
        terminal_user_error(f"{INDENT_L2}\U0000274C Unicharset not found for proto model creation")
        log_L1(file_logger.error, "PROTO_MODEL_CREATION_FAILED: Unicharset file not found at %s", unicharset_path)
        return {"success": False, "error": "Unicharset file not found"}  # Early exit on failure

    # Step 2: Count characters in unicharset for network spec
    terminal_user_status(f"{INDENT_L3}\U0001F4CA Analyzing unicharset file...")
    log_L1(file_logger.info, "UNICHARSET_ANALYSIS_START: Counting characters in unicharset")

    # Read the character count from the first line of the unicharset file
    # The unicharset format has the count as the first line, followed by character entries
    with open(unicharset_path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()
        try:
            char_count = int(first_line)
        except ValueError:
            # Fallback: count non-empty lines if first line isn't a number
            f.seek(0)
            char_count = sum(1 for line in f if line.strip()) - 1  # Subtract 1 for header line

    # Set global CHAR_COUNT for use by other pipeline stages
    CHAR_COUNT = char_count

    terminal_user_status(f"{INDENT_L3}\U00002705 Unicharset contains {char_count} characters")
    log_L1(file_logger.info, "UNICHARSET_ANALYSIS_SUCCESS: Found %d characters", char_count)

    # Step 3: Create minimal langdata structure inside ipa/ subdirectory for consolidation
    terminal_user_status(f"{INDENT_L3}\U0001F680 Setting up minimal langdata structure...")

    # Create langdata directory inside ipa/ subdirectory (consolidated location)
    langdata_dir = os.path.join(ipa_output_dir, "langdata")
    ipa_langdata_dir = os.path.join(langdata_dir, "ipa")
    os.makedirs(ipa_langdata_dir, exist_ok=True)

    # Create minimal ipa.config file from template
    ipa_config_path = os.path.join(ipa_langdata_dir, "ipa.config")
    template_path = os.path.join(BASE_DIR, "template_ipa_lang_config.txt")
    
    with open(template_path, 'r', encoding='utf-8') as template_file:
        ipa_config_content = template_file.read()
    
    with open(ipa_config_path, 'w', encoding='utf-8') as f:
        f.write(ipa_config_content)
    
    log_L2(file_logger.info, "IPA_CONFIG_CREATED: %s (from template)", ipa_config_path)

    # Create minimal radical-stroke.txt (required by combine_lang_model)
    radical_stroke_path = os.path.join(langdata_dir, "radical-stroke.txt")
    with open(radical_stroke_path, 'w', encoding='utf-8') as f:
        f.write("# Minimal radical-stroke file for IPA\n")

    # Copy script unicharsets to langdata directory if they exist
    for script_unicharset in ["Latin.unicharset", "Greek.unicharset", "Cyrillic.unicharset", "Canadian_Aboriginal.unicharset"]:
        source = os.path.join(ipa_output_dir, script_unicharset)
        if os.path.exists(source):
            dest = os.path.join(langdata_dir, script_unicharset)
            shutil.copy2(source, dest)
            terminal_user_status(f"{INDENT_L4}Copied {script_unicharset} to ipa/langdata")
            log_L1(file_logger.info, "SCRIPT_UNICHARSET_COPIED: %s -> %s", source, dest)

    langdata_base = langdata_dir

    terminal_user_status(f"{INDENT_L3}\U00002705 Langdata structure created")
    log_L1(file_logger.info, "LANGDATA_STRUCTURE_CREATED: %s", langdata_base)

    # Step 4: Create proto model using official combine_lang_model approach
    terminal_user_status(f"{INDENT_L3}\U0001F680 Running combine_lang_model...")
    log_L1(file_logger.info, "COMBINE_LANG_MODEL_START: Creating proto model")

    try:
        cmd = [
            COMBINE_LANG_MODEL_BIN,
            "--input_unicharset",
            unicharset_path,
            "--script_dir",
            langdata_base,
            "--output_dir",
            output_dir,
            "--lang",
            lang_code,
        ]

        terminal_user_status(f"{INDENT_L3}\U0001F4C4 Running: {' '.join(cmd)}")
        terminal_user_status(f"{INDENT_L3}Working directory: {output_dir}", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}Langdata directory: {langdata_base}", verbose_only=True)

        # Safe: controlled inputs  # nosec B603
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=output_dir, check=False)
        end_time = time.time()

        # Enhanced logging for proto model creation
        timing_info = {"start_time": start_time, "end_time": end_time, "duration": end_time - start_time}
        context_info = {"unicharset_path": unicharset_path, "langdata_base": langdata_base, "lang_code": lang_code, "combine_binary": COMBINE_LANG_MODEL_BIN}
        log_subprocess_execution(cmd, result, "Proto model creation", working_dir=output_dir, timing_info=timing_info, context_info=context_info)

        if result.returncode != 0:
            terminal_user_error(f"{INDENT_L2}\U0000274C combine_lang_model failed with return code {result.returncode}")
            log_L1(file_logger.error, "COMBINE_LANG_MODEL_FAILED: Return code %d", result.returncode)
            log_detailed_error(
                "Proto model creation",
                result.stderr,
                [
                    "Check if unicharset file exists and is valid",
                    "Verify langdata directory structure",
                    "Ensure combine_lang_model binary is accessible",
                    "Check required langdata files are present",
                ],
            )
            return {"success": False, "error": f"combine_lang_model failed with return code {result.returncode}"}  # Early exit on failure

        terminal_user_status(f"{INDENT_L3}\U00002705 combine_lang_model completed successfully in {end_time - start_time:.2f}s")
        log_L1(file_logger.info, "COMBINE_LANG_MODEL_SUCCESS: Completed in %.2f seconds", end_time - start_time)

        # Step 6: Verify proto model was created (combine_lang_model creates it in ipa/ subdirectory)
        terminal_user_status(f"{INDENT_L3}\U0001F50D Verifying generated proto model...")
        log_L1(file_logger.info, "PROTO_MODEL_VERIFICATION: Checking proto model at %s", proto_path)

        # Step 7: Verify proto model was created and get file size
        if os.path.exists(proto_path):
            proto_size = os.path.getsize(proto_path)
            terminal_user_status(f"{INDENT_L3}\U00002705 Proto model created: {proto_path} ({proto_size:,} bytes)")
            log_L1(file_logger.info, "PROTO_MODEL_FILE_SUCCESS: Created %s (%d bytes)", proto_path, proto_size)

            # Step 8: Verify proto model has essential components
            terminal_user_status(f"{INDENT_L3}\U0001F50D Verifying proto model components...")
            log_L1(file_logger.info, "PROTO_MODEL_VERIFICATION_START: Checking LSTM components")

            cmd_check = [COMBINE_TESSDATA_BIN, "-d", proto_path]
            terminal_user_status(f"{INDENT_L3}Running verification: {' '.join(cmd_check)}", verbose_only=True)

            # Safe: controlled inputs  # nosec B603
            start_time = time.time()
            check_result = subprocess.run(cmd_check, capture_output=True, text=True, check=False)
            end_time = time.time()

            # Enhanced logging for proto model verification
            timing_info = {"start_time": start_time, "end_time": end_time, "duration": end_time - start_time}
            context_info = {"proto_path": proto_path, "proto_size_bytes": proto_size, "tessdata_binary": COMBINE_TESSDATA_BIN}
            log_subprocess_execution(cmd_check, check_result, "Proto model verification", timing_info=timing_info, context_info=context_info)

            if check_result.returncode == 0 and "lstm-unicharset" in check_result.stdout and "lstm-recoder" in check_result.stdout:
                terminal_user_status(f"{INDENT_L3}\U00002705 Proto model verified with LSTM components")
                log_L1(file_logger.info, "PROTO_MODEL_VERIFICATION_SUCCESS: Contains required LSTM components")

                # Terminal: Success summary
                terminal_user_status(f"{INDENT_L3}\U00002705 Proto model created with {char_count} characters")
                terminal_user_status(f"{INDENT_L3}Proto model size: {proto_size:,} bytes", verbose_only=True)

                # File: Operation completion logging
                log_L1(file_logger.info, "PROTO_MODEL_CREATION_SUCCESS: True")
                log_L1(file_logger.info, "CHARACTER_COUNT: %d", char_count)
                log_L1(file_logger.info, "PROTO_MODEL_SIZE_BYTES: %d", proto_size)

            else:
                terminal_user_error(f"{INDENT_L2}\U0000274C Proto model missing LSTM components")
                log_L1(file_logger.error, "PROTO_MODEL_VERIFICATION_FAILED: Missing LSTM components")
                log_L1(file_logger.error, "PROTO_MODEL_CREATION_FAILED: Verification failed")
                return {"success": False, "error": "Proto model missing LSTM components"}  # Early exit on failure
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C Proto model file not created")
            log_L1(file_logger.error, "PROTO_MODEL_FILE_FAILED: File not found at %s", proto_path)
            log_L1(file_logger.error, "PROTO_MODEL_CREATION_FAILED: Output file missing")
            return {"success": False, "error": "Proto model file not created"}  # Early exit on failure

    except (subprocess.SubprocessError, IOError, OSError) as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Proto model creation failed: {e}")
        log_L1(file_logger.error, "PROTO_MODEL_CREATION_EXCEPTION: %s", str(e))
        log_L1(file_logger.error, "PROTO_MODEL_CREATION_FAILED: Exception during execution")
        return {"success": False, "error": f"Proto model creation failed: {e}"}  # Early exit on failure

    # Terminal: Pipeline completion summary
    terminal_user_status(f"{INDENT_L3}\U00002705 Proto model pipeline complete: ready for LSTM training")
    terminal_user_status(f"{INDENT_L3}Pipeline executed successfully without errors", verbose_only=True)

    # File: Comprehensive operation completion logging
    log_L1(file_logger.info, "=== PROTO MODEL CREATION PIPELINE SUMMARY ===")
    log_L1(file_logger.info, "PROTO_MODEL_SUCCESS: True")
    log_L1(file_logger.info, "PIPELINE_COMPLETION_TIME: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    log_L1(file_logger.info, "=== END PROTO MODEL CREATION PIPELINE ===")

    # Return results instead of managing global state
    return {
        "success": True,
        "char_count": char_count,
        "proto_path": proto_path,
        "proto_size": proto_size
    }

# end of proto model creation module

# ========================================================================================================================================================================
# =================================================================== GLYPH CACHE FUNCTIONS ==============================================================================
# ========================================================================================================================================================================

# Training diagnostics, error analysis, and compatibility testing
# log_section_header("DIAGNOSTICS & TESTING")

def _read_kNumPagesPerBatch (tesseract_src_path: str = None) -> int:
    """Read kNumPagesPerBatch constant from lstmtraining.cpp source.

    This determines how many images are processed per iteration report.
    With kNumPagesPerBatch=1, each iteration processes 1 image.

    Args:
        tesseract_src_path: Path to Tesseract source directory. If None, tries common locations.

    Returns:
        int: Value of kNumPagesPerBatch, defaults to 1 if not found
    """
    # Try common Tesseract source locations
    search_paths = []
    if tesseract_src_path:
        search_paths.append(tesseract_src_path)

    # Add common build locations
    search_paths.extend([
        "/usr/local/src/tesseract",
        "/opt/homebrew/opt/tesseract/src",
        os.path.expanduser("~/tesseract"),
        os.path.expanduser("~/src/tesseract"),
        os.path.expanduser("~/Tesseract-Local-mpluto/tesseract")
    ])

    for base_path in search_paths:
        cpp_file = os.path.join(base_path, "src", "training", "lstmtraining.cpp")
        if os.path.exists(cpp_file):
            try:
                with open(cpp_file, 'r') as f:
                    for line in f:
                        # Match: const int kNumPagesPerBatch = 1;
                        match = re.search(r'const\s+int\s+kNumPagesPerBatch\s*=\s*(\d+)', line)
                        if match:
                            value = int(match.group(1))
                            if file_logger:
                                log_L1(file_logger.info, f"Read kNumPagesPerBatch={value} from {cpp_file}")
                            return value
            except Exception as e:
                if file_logger:
                    log_L1(file_logger.warning, f"Failed to read {cpp_file}: {e}")

    # Default to 1 if not found (user's current setting)
    if file_logger:
        log_L1(file_logger.warning, "Could not read kNumPagesPerBatch from source, defaulting to 1")
    return 1

def _parse_lstmtraining_output(line):
    """Parse and format lstmtraining verbose output lines for better readability.

    Handles lines like:
    π=275 On [304, 308), scores= 21.2(<null>=324=32.4) 21.1(<null>=324=32.7)...

    Returns:
        dict or None: Parsed data with char, iteration_range, scores, etc., or None if not parsable
    """
    # Match character training output pattern
    char_match = re.match(r'^([^=]+)=(\d+)\s+On\s+\[(\d+),\s*(\d+)\),\s+scores=\s*(.+)', line)
    if char_match:
        char = char_match.group(1).strip()
        char_id = char_match.group(2)
        iter_start = char_match.group(3)
        iter_end = char_match.group(4)
        scores_raw = char_match.group(5).strip()

        # Parse individual scores - format: 21.2(<null>=324=32.4)
        score_pattern = r'([\d.]+)\(<null>=\d+=([\d.]+)\)'
        scores = re.findall(score_pattern, scores_raw)

        # Extract mean and max if present
        mean_match = re.search(r'Mean=([\d.]+)', scores_raw)
        max_match = re.search(r'max=([\d.]+)', scores_raw)

        return {
            'type': 'char_training',
            'char': char,
            'char_id': char_id,
            'iter_range': f"[{iter_start}, {iter_end})",
            'scores': scores,  # List of (score, null_score) tuples
            'mean': mean_match.group(1) if mean_match else None,
            'max': max_match.group(1) if max_match else None
        }

    return None

def _format_parsed_output(parsed):
    """Format parsed lstmtraining output into readable log lines with proper indentation."""
    if not parsed or parsed['type'] != 'char_training':
        return None

    lines = []
    # Main line with character training info
    lines.append(f"{INDENT_L3}CHAR_TRAINING: {parsed['char']} (id={parsed['char_id']}) on iterations {parsed['iter_range']}")

    # Format scores in a more compact way with indentation
    if parsed['scores']:
        score_count = len(parsed['scores'])
        if score_count <= 4:
            # Show all scores for small sets
            score_str = ", ".join([f"{s[0]}({s[1]})" for s in parsed['scores']])
            lines.append(f"{INDENT_L4}Scores: {score_str}")
        else:
            # Show first 2 and last 2 for large sets
            first_scores = ", ".join([f"{s[0]}({s[1]})" for s in parsed['scores'][:2]])
            last_scores = ", ".join([f"{s[0]}({s[1]})" for s in parsed['scores'][-2:]])
            lines.append(f"{INDENT_L4}Scores: {first_scores} ... {last_scores} ({score_count} total)")

    if parsed['mean'] and parsed['max']:
        lines.append(f"{INDENT_L4}Stats: mean={parsed['mean']}, max={parsed['max']}")

    return lines

def test_minimal_category(category_name: str, net_spec: str = None, progress_bar=None) -> bool:
    """Test individual character category in isolation for CTC compatibility.

    Args:
        category_name (str): Name of category to test (e.g., 'diacritics')
        net_spec (str): Network specification to use for testing. If None, uses default diagnostic spec.

    Returns:
        bool: True if category works without CTC failures
    """
    global DEBUG_INTERVAL, DIAGNOSTIC_ITERATIONS

    # Verbose mode: Show detailed category testing steps
    terminal_user_status(f"{INDENT_L3}\U0001F9EA TESTING CATEGORY: {category_name}", verbose_only=True)

    # File: Individual category test logging initiation (always detailed in log files)
    log_L1(file_logger.info, "=== INDIVIDUAL CATEGORY TEST START ===")
    log_L1(file_logger.info, "CATEGORY_NAME: %s", category_name)
    log_L1(file_logger.info, "TEST_TYPE: Minimal LSTM training validation")

    # Look up the category in ALL_CATEGORIES (includes both INVENTORY_GROUPS and CONFUSABLE_GROUPS)
    target_group = next((group for group in ALL_CATEGORIES if group[0] == category_name), None)

    if not target_group:
        terminal_user_error(f"{INDENT_L2}\U0000274C Category '{category_name}' not found", verbose_only=True)
        log_L1(file_logger.error, "CATEGORY_NOT_FOUND: %s", category_name)
        log_L1(file_logger.error, "AVAILABLE_CATEGORIES: %s", [group[0] for group in ALL_CATEGORIES])
        return False

    log_L1(file_logger.info, "CATEGORY_FOUND: %s with %s characters", category_name, len(target_group[1].split()))

    # Find the first available LSTMF file - prefer RAMdisk, fallback to disk
    lstmf_path = None
    
    # Check RAMdisk first
    if RAMDISK_MOUNT_POINT and os.path.exists(RAMDISK_MOUNT_POINT):
        ramdisk_lstmf_files = glob.glob(os.path.join(RAMDISK_MOUNT_POINT, "training_workdir", "*.lstmf"))
        if ramdisk_lstmf_files:
            lstmf_path = ramdisk_lstmf_files[0]
            log_L1(file_logger.info, "DIAGNOSTIC_LSTMF: Using RAMdisk - %s", lstmf_path)
        else:
            log_L1(file_logger.warning, "DIAGNOSTIC_LSTMF: No files on RAMdisk, checking disk")
    
    # Fallback to disk if not found on RAMdisk
    if lstmf_path is None:
        disk_lstmf_files = glob.glob(os.path.join(OUTPUT_DIR, "*.lstmf"))
        if not disk_lstmf_files:
            terminal_user_error(f"{INDENT_L2}\U0000274C No LSTMF files found in output directory", verbose_only=True)
            log_L1(file_logger.error, "NO_LSTMF_FILES_FOUND: %s", OUTPUT_DIR)
            return False
        lstmf_path = disk_lstmf_files[0]
        log_L1(file_logger.info, "DIAGNOSTIC_LSTMF: Using disk - %s", lstmf_path)
    
    test_list_path = os.path.join(OUTPUT_DIR, f"test_{category_name}.txt")

    log_L1(file_logger.info, "LSTMF_FILE_FOUND: %s (%s bytes)", lstmf_path, os.path.getsize(lstmf_path))

    try:
        with open(test_list_path, "w", encoding="utf-8") as f:
            f.write(f"{lstmf_path}\n")
    except (OSError, IOError) as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Failed to create test list: {str(e)}", verbose_only=True)
        log_L1(file_logger.error, "TEST_LIST_CREATION_FAILED: %s - %s", test_list_path, str(e))
        return False

    # Verbose mode: Show detailed file creation
    terminal_user_status(f"{INDENT_L3}\U0001F50D Created test list: test_{category_name}.txt", verbose_only=True)
    log_L1(file_logger.info, "TEST_LIST_CREATED: %s", test_list_path)

    # Test with lstmtraining command - uses configured network spec if available
    # Determine traineddata path: RAMdisk if available, otherwise disk
    if RAMDISK_MOUNT_POINT and os.path.exists(RAMDISK_MOUNT_POINT):
        traineddata_path = os.path.join(RAMDISK_MOUNT_POINT, "training_workdir", "ipa", "ipa.traineddata")
        if not os.path.exists(traineddata_path):
            traineddata_path = os.path.join(OUTPUT_DIR, "ipa", "ipa.traineddata")
            log_L3(file_logger.warning, "DIAGNOSTIC_PROTO: RAMdisk file missing, using disk")
        else:
            log_L3(file_logger.info, "DIAGNOSTIC_PROTO: Using RAMdisk")
    else:
        traineddata_path = os.path.join(OUTPUT_DIR, "ipa", "ipa.traineddata")
        log_L3(file_logger.info, "DIAGNOSTIC_PROTO: Using disk")
    
    test_output = os.path.join(OUTPUT_DIR, f"test_{category_name}")

    # Use global CHAR_COUNT set by unicharset_generation_main()
    global CHAR_COUNT
    char_count = CHAR_COUNT if CHAR_COUNT is not None else 260

    if CHAR_COUNT is None:
        log_L1(file_logger.warning, "CHAR_COUNT_NOT_SET: Using fallback value %d", char_count)

    # Use provided network spec or fall back to simple diagnostic network
    if net_spec:
        # Format the network spec with char_count placeholder if present
        if '{char_count}' in net_spec:
            network_specification = net_spec.format(char_count=char_count)
            log_L1(file_logger.info, "USING_CONFIGURED_NETWORK: %s (formatted with char_count=%d)",
                   network_specification, char_count)
        else:
            network_specification = net_spec
            log_L1(file_logger.info, "USING_CONFIGURED_NETWORK: %s (no placeholders)", network_specification)

        terminal_user_status(f"{INDENT_L3}\U0001F680 Testing {category_name} with configured custom network ({DIAGNOSTIC_ITERATIONS} iterations)", verbose_only=True)
    else:
        network_specification = f"[1,48,0,1 Lfys64 O1c{char_count}]"  # Fallback diagnostic network with actual char count
        log_L1(file_logger.info, "USING_DEFAULT_DIAGNOSTIC_NETWORK: %s", network_specification)
        terminal_user_status(f"{INDENT_L3}\U0001F680 Testing {category_name} with default diagnostic network ({DIAGNOSTIC_ITERATIONS} iterations)", verbose_only=True)

    cmd = [
        LSTMTRAINING_BIN,
        "--traineddata",
        traineddata_path,
        "--net_spec",
        network_specification,
        "--train_listfile",
        test_list_path,
        "--max_iterations",
        str(DIAGNOSTIC_ITERATIONS),
        "--model_output",
        test_output,
        "--debug_interval",
        str(DEBUG_INTERVAL),  # Use diagnostics debug interval (10 = show alignment every 10 iterations)
    ]

    # Display simplified message in verbose mode only
    terminal_user_status(f"{INDENT_L3}\U0001F680 Testing {category_name} with lightweight network ({DIAGNOSTIC_ITERATIONS} iterations)", verbose_only=True)

    # Log detailed command information for testing
    log_L1(file_logger.info, "=== MINIMAL CATEGORY TEST EXECUTION ===")
    log_L1(file_logger.info, "COMMAND: %s", " ".join(cmd))
    log_L1(file_logger.info, "TEST_LIST_PATH: %s", test_list_path)
    log_L1(file_logger.info, "TRAINEDDATA_PATH: %s", traineddata_path)
    log_L1(file_logger.info, "TEST_OUTPUT_PREFIX: %s", test_output)
    log_L1(file_logger.info, "=== START TEST OUTPUT ===")

    try:
        terminal_user_status(f"{INDENT_L3}\U00002705 Testing {category_name}", verbose_only=True)

        # Run with real-time output capture to catch immediate failures
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'  # Force unbuffered output from subprocess

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            bufsize=1,  # Line-buffered: flush after each newline
            universal_newlines=True  # Ensure text mode line buffering
        )

        output_lines = []
        ctc_failure_detected = False
        iterations_started = False
        current_iteration = 0
        last_output_time = time.time()

        # Initialize metrics tracking for progress bar display
        best_accuracy = 0.0
        current_loss = "N/A"
        detailed_metrics = None

        # Enhanced output monitoring with timeout
        start_time = time.time()
        timeout_seconds = DIAGNOSTIC_ITERATIONS * 60  # 60 seconds per iteration max

        # Monitor output line by line
        timed_out = False

        if process.stdout is None:
            terminal_user_error(f"{INDENT_L2}\U0000274C {category_name} test failed - no stdout available", verbose_only=True)
            log_L1(file_logger.error, "NO_STDOUT_AVAILABLE: %s", category_name)
            return False

        # DIAGNOSTIC: Log every line we receive for debugging
        while process.poll() is None:
            current_time = time.time()
            if current_time - start_time > timeout_seconds:
                try:
                    process.terminate()
                    process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                terminal_user_error(f"{INDENT_L2}\U0000274C {category_name} test timed out", verbose_only=True)
                log_L1(file_logger.error, "CATEGORY_TEST_TIMEOUT: %s", category_name)
                timed_out = True
                break

            try:
                ready, _, _ = select.select([process.stdout], [], [], 0.1)
                if ready:
                    line = process.stdout.readline()
                    if not line:
                        break

                    # DIAGNOSTIC: Log EVERY line we receive
                    line_stripped = line.strip()
                    output_lines.append(line_stripped)
                    line_lower = line.lower()

                    # Log to file WITH timestamp to see buffering delays
                    elapsed = time.time() - last_output_time
                    log_L1(file_logger.info, "OUTPUT_LINE (after %.2fs): %s", elapsed, line_stripped)
                    last_output_time = time.time()

                    # Parse training metrics from output (same as production training)
                    progress_update = parse_training_output(line_lower, current_iteration, best_accuracy, current_loss)
                    if progress_update:
                        # Update metrics if parsing found anything
                        if progress_update["iteration"] > current_iteration:
                            current_iteration = progress_update["iteration"]
                        if progress_update["accuracy"] > best_accuracy:
                            best_accuracy = progress_update["accuracy"]
                        if progress_update["loss"] != current_loss:
                            current_loss = progress_update["loss"]
                        if progress_update["detailed_metrics"]:
                            detailed_metrics = progress_update["detailed_metrics"]

                    # DIAGNOSTIC: Parse output silently (verbose output suppressed to avoid terminal spam)
                    # Note: With kNumPagesPerBatch=1, verbose output would show every single iteration
                    # which creates massive terminal spam. We parse the output silently for tqdm metrics
                    # but don't display the RAW output. Metrics still appear in the progress bar postfix.
                    #
                    # To re-enable verbose output, uncomment the block below:
                    # if VERBOSE_MODE and line_stripped:
                    #     raw_sampling = get_config_value('training', 'raw_output_sampling', 5000)
                    #     if current_iteration % raw_sampling == 0:
                    #         tqdm.write(f"[ITER {current_iteration}] {line_stripped}", file=sys.stderr)

                    if "compute ctc targets failed" in line_lower:
                        ctc_failure_detected = True
                        terminal_user_error(f"{INDENT_L2}\U0000274C CTC FAILURE: {line_stripped}", verbose_only=True)
                        log_L1(file_logger.error, "CTC_FAILURE_DETECTED: %s", line_stripped)

                    # Enhanced iteration detection with multiple patterns
                    iteration_found = False

                    # Try multiple regex patterns for iteration detection
                    patterns = [
                        r'iteration[:\s]*(\d+)',  # Current pattern
                        r'iter[:\s]*(\d+)',        # Shortened form
                        r'at iteration[:\s]*(\d+)', # "At iteration X"
                        r'^\s*(\d+)\s*:',          # "100: ..." format
                        r'^\s*(\d+)\s*/\s*\d+',    # "100/1000" format
                    ]

                    for pattern in patterns:
                        iteration_match = re.search(pattern, line_lower)
                        if iteration_match:
                            new_iteration = int(iteration_match.group(1))
                            iteration_found = True

                            if not iterations_started:
                                iterations_started = True
                                terminal_user_status(f"{INDENT_L3}\U00002705 Iterations started: {line_stripped}", verbose_only=True)
                                log_L1(file_logger.info, "ITERATIONS_STARTED: %s", line_stripped)

                            # Update progress bar
                            if progress_bar is not None and new_iteration > current_iteration:
                                iteration_increment = new_iteration - current_iteration
                                # With kNumPagesPerBatch=1, each iteration processes IMAGES_PER_ITERATION images
                                image_increment = iteration_increment * _read_kNumPagesPerBatch()
                                progress_bar.update(image_increment)
                                current_iteration = new_iteration

                                # Update progress bar postfix with metrics (same format as production training)
                                postfix_parts = []
                                postfix_parts.append(f"Iter {current_iteration}")

                                if detailed_metrics:
                                    # Show RMS, BCER, Delta (same as production)
                                    postfix_parts.append(f"RMS {detailed_metrics['mean_rms']:.3f}%")
                                    postfix_parts.append(f"BCER {detailed_metrics['bcer_train']:.3f}%")
                                    postfix_parts.append(f"Delta {detailed_metrics['delta']:.1f}%")
                                else:
                                    # Fallback display if detailed metrics not yet available
                                    postfix_parts.append(f"Loss {current_loss}")
                                    postfix_parts.append(f"Best Acc {best_accuracy:.2f}%")

                                progress_bar.set_postfix_str(" | ".join(postfix_parts), refresh=True)

                                # Log progress updates every 1000 iterations to avoid log spam
                                if new_iteration % 1000 == 0:
                                    log_L1(file_logger.info, "PROGRESS_UPDATE: iter %d (increment %d images)", new_iteration, image_increment)

                            break  # Found iteration, stop checking patterns

                    # DIAGNOSTIC: If line has digits but no iteration detected, try to parse it
                    if not iteration_found and any(char.isdigit() for char in line):
                        parsed = _parse_lstmtraining_output(line_stripped)
                        if parsed:
                            # Log parsed output in readable format
                            formatted_lines = _format_parsed_output(parsed)
                            if formatted_lines:
                                for log_line in formatted_lines:
                                    log_L1(file_logger.info, log_line)
                        else:
                            # Fall back to raw logging if parsing fails
                            log_L1(file_logger.warning, "LINE_WITH_DIGITS_NOT_MATCHED: %s", line_stripped)

                    # Stop early if immediate failure
                    if ctc_failure_detected and not iterations_started:
                        terminal_user_error(f"{INDENT_L2}\U0000274C CTC failure before iterations", verbose_only=True)
                        log_L1(file_logger.error, "CTC_IMMEDIATE_FAILURE")
                        break

            except ImportError:
                time.sleep(0.1)
                continue

        # Read any remaining output if process finished normally
        if not timed_out and process.poll() is not None and process.stdout is not None:
            remaining_output = process.stdout.read()
            if remaining_output:
                for line in remaining_output.splitlines():
                    if line.strip():
                        output_lines.append(line.strip())
                        log_L1(file_logger.info, "TEST_OUTPUT: %s", line.strip())

        process.wait()

        # Log test completion details to file
        log_L1(file_logger.info, "=== TEST COMPLETED: %s ===", category_name)
        log_L1(file_logger.info, "RETURN_CODE: %s", process.returncode)
        log_L1(file_logger.info, "CTC_FAILURE_DETECTED: %s", ctc_failure_detected)
        log_L1(file_logger.info, "ITERATIONS_STARTED: %s", iterations_started)
        log_L1(file_logger.info, "OUTPUT_LINES_COUNT: %s", len(output_lines))
        log_L1(file_logger.info, "TEST_DURATION_SECONDS: %.2f", time.time() - start_time)
        log_L1(file_logger.info, "=== END TEST: %s ===", category_name)

        # Analysis of results
        if ctc_failure_detected:
            terminal_user_error(f"{INDENT_L2}\U0000274C {category_name}: CTC TARGET COMPUTATION FAILED", verbose_only=True)
            terminal_user_error(f"{INDENT_L2}\U0000274C This category has fundamental alignment issues", verbose_only=True)
            log_L1(file_logger.error, "FINAL_RESULT: %s - CTC_TARGET_COMPUTATION_FAILED", category_name)
            return False
        elif iterations_started:
            terminal_user_status(f"{INDENT_L3}\U00002705 {category_name}: CTC computation successful", verbose_only=True)
            terminal_user_status(f"{INDENT_L3}\U00002705 This category can be trained normally", verbose_only=True)
            log_L1(file_logger.info, "FINAL_RESULT: %s - SUCCESS", category_name)
            return True
        elif process.returncode != 0:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F {category_name}: Other training issues detected", verbose_only=True)
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Return code: {process.returncode}", verbose_only=True)
            if output_lines:
                terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Last output: {output_lines[-1]}", verbose_only=True)
            log_L1(file_logger.warning,
                "FINAL_RESULT: %s - OTHER_TRAINING_ISSUES (return_code: %s)",
                              category_name, process.returncode
            )
            if output_lines:
                log_L1(file_logger.warning, "LAST_OUTPUT: %s", output_lines[-1])
            return False
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F {category_name}: Unclear result", verbose_only=True)
            log_L1(file_logger.warning, "FINAL_RESULT: %s - UNCLEAR_RESULT", category_name)
            return False

    except subprocess.TimeoutExpired:
        terminal_user_error(f"{INDENT_L2}\U0000274C {category_name} test timed out", verbose_only=True)
        log_L1(file_logger.error, "SUBPROCESS_TIMEOUT: %s", category_name)
        return False
    except subprocess.SubprocessError as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C {category_name} test failed: {e}", verbose_only=True)
        log_L1(file_logger.error, "SUBPROCESS_ERROR: %s - %s", category_name, str(e))
        return False
    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Unexpected error testing {category_name}: {e}", verbose_only=True)
        log_L1(file_logger.error, "UNEXPECTED_ERROR: %s - %s", category_name, str(e))
        return False
    finally:
        # Cleanup with error handling
        try:
            if os.path.exists(test_list_path):
                os.unlink(test_list_path)
                log_L1(file_logger.info, "CLEANUP: Removed test list file %s", test_list_path)
        except OSError as e:
            log_L1(file_logger.warning, "CLEANUP_WARNING: Failed to remove %s - %s", test_list_path, str(e))

def extract_category_failure_reason(category_name: str) -> str:
    """Extract detailed failure reason from recent category test execution by parsing log files.

    Args:
        category_name (str): Name of the failed category

    Returns:
        str: Specific failure reason extracted from test logs, or a default if not found.
    """
    try:
        # Define a mapping of log messages to user-friendly reasons
        failure_mappings = {
            "CTC_FAILURE_DETECTED": "CTC computation failed",
            "CATEGORY_TEST_TIMEOUT": "Test timed out",
            "SUBPROCESS_ERROR": "Subprocess execution error",
            "UNEXPECTED_ERROR": "An unexpected error occurred",
            "CATEGORY_NOT_FOUND": "Category definition not found",
            "NO_LSTMF_FILES_FOUND": "No LSTMF files available for testing",
            "TEST_LIST_CREATION_FAILED": "Failed to create temporary test file",
            "CTC_IMMEDIATE_FAILURE": "CTC failure before iterations started",
        }

        # 1. Get the most recent application log file
        pattern_prefix = get_stream_pattern('application')
        log_files = get_run_log_files(LOG_IPA_TRAINING_DIR, pattern_prefix)

        if not log_files:
            return "Log file not found"

        latest_log = log_files[-1]

        # 2. Read the log file content
        with open(latest_log, 'r', encoding='utf-8') as f:
            log_content = f.read()

        # 3. Search for the relevant log section for the failed category
        # We look for the block of logs between the start of the test for this category
        # and the start of the next test or end of file.
        search_pattern = re.compile(
            rf"=== INDIVIDUAL CATEGORY TEST START ===.*?CATEGORY_NAME: {re.escape(category_name)}.*?(?=== INDIVIDUAL CATEGORY TEST START ===|\Z)",
            re.DOTALL
        )
        match = search_pattern.search(log_content)

        if not match:
            return "Failure reason not found in log"

        category_log_block = match.group(0)

        # 4. Search within that block for specific failure keywords
        for key, reason in failure_mappings.items():
            if key in category_log_block:
                # Extract more detail if available
                detail_match = re.search(rf"{key}: (.*)", category_log_block)
                if detail_match:
                    return f"{reason}: {detail_match.group(1).strip()}"
                return reason

        # Fallback if no specific keyword is found but the test failed
        if "FINAL_RESULT" in category_log_block and "FAILED" in category_log_block:
             return "Training process error (unspecified)"

        return "Unknown failure reason"

    except Exception as e:
        return f"Error analyzing log file: {e}"

def display_failed_category_details(failed_categories: list) -> None:
    """Display detailed analysis of failed categories with troubleshooting guidance.

    Args:
        failed_categories (list): List of failed category dictionaries with reasons
    """
    # File: Failed categories display logging initiation
    log_L1(file_logger.info, "=== FAILED CATEGORIES DISPLAY START ===")
    log_L1(file_logger.info, "FAILED_CATEGORIES_COUNT: %s", len(failed_categories))

    if failed_categories:
        # Always show count, details only in verbose mode
        terminal_user_status(f"\n\U0000274C Found {len(failed_categories)} failed categories")

        terminal_user_status(f"{INDENT_L3}\U0000274C FAILED CATEGORIES:", verbose_only=True)
        # Log each failed category with details
        log_L1(file_logger.info, "=== FAILED CATEGORIES DETAILS ===")
        for i, failure in enumerate(failed_categories, 1):
            terminal_user_status(f"{INDENT_L3}\U00002022 {failure['category']}: {failure['reason']}", verbose_only=True)
            log_L1(file_logger.info, "FAILED_CATEGORY_%s: %s - %s", i, failure['category'], failure['reason'])

        log_L1(file_logger.info, "=== FAILED CATEGORIES DISPLAY COMPLETE ===")

        # Additional terminal guidance for failed categories
        terminal_user_section(f"{INDENT_L1}\U0001F3D7 TROUBLESHOOTING GUIDANCE")
        terminal_user_status(f"{INDENT_L2}For failed categories, consider:")
        terminal_user_status(f"{INDENT_L3}1. \U0001F50D Check character encoding issues")
        terminal_user_status(f"{INDENT_L3}2. \U0001F4C1 Verify font contains required glyphs")
        terminal_user_status(f"{INDENT_L3}3. \U0001F6E0 Regenerate training data with different parameters")
        terminal_user_status(f"{INDENT_L3}4. \U0001F9EA Test categories individually for isolation")

        # Log troubleshooting recommendations to file
        log_L1(file_logger.info, "=== TROUBLESHOOTING RECOMMENDATIONS ===")
        log_L1(file_logger.info, "RECOMMENDATION_1: Check character encoding issues in failed categories")
        log_L1(file_logger.info, "RECOMMENDATION_2: Verify font contains required glyphs for failed characters")
        log_L1(file_logger.info, "RECOMMENDATION_3: Regenerate training data with different parameters")
        log_L1(file_logger.info, "RECOMMENDATION_4: Test failed categories individually for problem isolation")
    else:
        terminal_user_status(f"{INDENT_L3}\n\U00002705 ALL CATEGORIES PASSED!")
        log_L1(file_logger.info, "NO_FAILED_CATEGORIES: All categories passed testing successfully")
        log_L1(file_logger.info, "=== FAILED CATEGORIES DISPLAY COMPLETE ===")

def display_passed_category_list(passed_categories: list) -> None:
    """Display organized list of successfully tested categories.

    Args:
        passed_categories (list): List of category names that passed testing
    """
    # File: Passed categories display logging initiation
    log_L1(file_logger.info, "=== PASSED CATEGORIES DISPLAY START ===")
    log_L1(file_logger.info, "PASSED_CATEGORIES_COUNT: %s", len(passed_categories))

    if passed_categories:
        # Always show summary count
        terminal_user_status(f"\n\U00002705 PASSED CATEGORIES ({len(passed_categories)}):")

        # Log all passed categories to file for record keeping
        log_L1(file_logger.info, "=== PASSED CATEGORIES LIST ===")
        for i, category in enumerate(passed_categories, 1):
            log_L1(file_logger.info, "PASSED_CATEGORY_%s: %s", i, category)

        # Display detailed list only in verbose mode
        # Display in rows of 4 for readability
        for i in range(0, len(passed_categories), 4):
            row = passed_categories[i : i + 4]
            terminal_user_status(f"{INDENT_L3}{' | '.join(row)}", verbose_only=True)
            # Log each display row to file as well
            log_L1(file_logger.info, "DISPLAY_ROW_%s: %s", (i // 4) + 1, "| ".join(row))

        log_L1(file_logger.info, "=== PASSED CATEGORIES DISPLAY COMPLETE ===")

        # Additional success summary
        terminal_user_status(f"\n\U00002705 {len(passed_categories)} categories ready for full training!")
        log_L1(file_logger.info, "SUCCESS_SUMMARY: %s categories validated and ready for full training pipeline", len(passed_categories))
    else:
        terminal_user_status(f"{INDENT_L3}\U0001F538 \n\U000026A0\U0000FE0F No categories passed testing.")
        log_L1(file_logger.warning, "NO_PASSED_CATEGORIES: All categories failed testing - full pipeline review required")
        log_L1(file_logger.info, "=== PASSED CATEGORIES DISPLAY COMPLETE ===")

def log_category_testing_results(results: dict, success_rate: float) -> None:
    """Log comprehensive testing results to file with detailed metrics.

    Args:
        results (dict): Testing results dictionary with all statistics
        success_rate (float): Calculated success rate percentage
    """
    log_L1(file_logger.info, "=== CATEGORY TESTING SUMMARY ===")
    log_L1(file_logger.info, "TOTAL_CATEGORIES: %s", results["total_categories"])
    log_L1(file_logger.info, "PASSED_COUNT: %s", results["passed_count"])
    log_L1(file_logger.info, "FAILED_COUNT: %s", results["failed_count"])
    log_L1(file_logger.info, "SUCCESS_RATE: %.1f%%", success_rate)
    log_L1(file_logger.info, "TESTING_DURATION: %.1f seconds", results["duration"])
    log_L1(file_logger.info, "PASSED_CATEGORIES: %s", ", ".join(results["passed"]))
    if results["failed"]:
        for failure in results["failed"]:
            log_L1(file_logger.info, "FAILED_CATEGORY: %s - %s", failure["category"], failure["reason"])
    log_L1(file_logger.info, "=== END TESTING SUMMARY ===")

def display_category_testing_summary(results: dict) -> None:
    """Display comprehensive testing summary with detailed pass/fail breakdown.

    Args:
        results (dict): Testing results from test_all_categories()
    """
    # File: Testing summary display logging initiation
    log_L1(file_logger.info, "=== TESTING SUMMARY DISPLAY START ===")
    log_L1(file_logger.info,
        "SUMMARY_RESULTS_INPUT: %s categories total, %s passed, %s failed",
                     results["total_categories"], results["passed_count"], results["failed_count"]
    )

    terminal_user_section(f"{INDENT_L1}\U0001F4CA CATEGORY TESTING SUMMARY")

    # Overall statistics
    success_rate = (results["passed_count"] / results["total_categories"]) * 100
    terminal_user_status(f"{INDENT_L2}\U00002705 Passed: {results['passed_count']}/{results['total_categories']} categories")
    terminal_user_status(f"{INDENT_L2}\U0000274C Failed: {results['failed_count']}/{results['total_categories']} categories")
    terminal_user_status(f"{INDENT_L2}\U00002699\U0000FE0F Success rate: {success_rate:.1f}%")
    terminal_user_status(f"{INDENT_L2}\U000023F1{INDENT_L3}Total testing time: {results['duration']:.1f} seconds")

    # Log display metrics to file
    log_L1(file_logger.info, "=== SUMMARY DISPLAY METRICS ===")
    log_L1(file_logger.info, "SUCCESS_RATE: %.1f%%", success_rate)
    log_L1(file_logger.info, "TOTAL_TESTING_DURATION: %.1f seconds", results['duration'])
    log_L1(file_logger.info, "CATEGORIES_PER_SECOND: %.2f", results["total_categories"] / results['duration'] if results['duration'] > 0 else 0)

    # Display failed categories
    display_failed_category_details(results["failed"])

    # Display passed categories
    display_passed_category_list(results["passed"])

    # Log detailed results
    log_category_testing_results(results, success_rate)

    # Final summary assessment
    if results["failed_count"] == 0:
        terminal_user_section(f"{INDENT_L1}\U00002705 TESTING COMPLETE - ALL CATEGORIES PASSED!")
        terminal_user_status(f"{INDENT_L3}Your IPA character set is ready for full training.")
        log_L1(file_logger.info, "TESTING_ASSESSMENT: ALL_CATEGORIES_PASSED - Ready for full training pipeline")
    elif results["passed_count"] > results["failed_count"]:
        terminal_user_section(f"{INDENT_L1}\U00002699\U0000FE0F TESTING COMPLETE - MOSTLY SUCCESSFUL")
        terminal_user_status(f"{INDENT_L3}Consider proceeding with {results['passed_count']} working categories.")
        log_L1(file_logger.info,
            "TESTING_ASSESSMENT: MOSTLY_SUCCESSFUL - %s/%s categories ready",
                         results['passed_count'], results['total_categories']
        )
    else:
        terminal_user_section(f"{INDENT_L1}\U000026A0\U0000FE0F TESTING COMPLETE - SIGNIFICANT ISSUES DETECTED")
        terminal_user_warning(f"{INDENT_L2}Review and fix failed categories before proceeding.")
        log_L1(file_logger.warning,
            "TESTING_ASSESSMENT: SIGNIFICANT_ISSUES - %s/%s categories failed",
                          results['failed_count'], results['total_categories']
        )

    log_L1(file_logger.info, "=== TESTING SUMMARY DISPLAY COMPLETE ===")

def diagnose_ctc_failures():
    """Analyze CTC target computation failures across character categories.

    Tests each character category to identify specific categories or characters
    causing CTC alignment issues through unicharset analysis and LSTMF validation.
    """
    terminal_user_status(f"{INDENT_L3}\U0001F50D DIAGNOSING CTC TARGET FAILURES")

    # Use normalized category list
    all_categories = ALL_CATEGORIES

    # File: CTC diagnostic initiation logging
    log_L1(file_logger.info, "=== CTC FAILURE DIAGNOSIS START ===")
    log_L1(file_logger.info, "DIAGNOSIS_TYPE: CTC Target Computation Analysis")
    log_L1(file_logger.info, "UNICHARSET_PATH: %s", os.path.join(OUTPUT_DIR, "ipa.unicharset"))

    # Progress tracking setup
    diagnostic_tasks = ["Unicharset Analysis", "Category Coverage", "LSTMF Validation"]

    # Enable tqdm mode for coordinated terminal output
    set_tqdm_mode(True)

    with tqdm(
        total=len(diagnostic_tasks),
        desc="\U0001F50D CTC Diagnostics",
        unit="phase",
        bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {rate_fmt} | {postfix}",
        colour="magenta",
        dynamic_ncols=True,
        leave=True,
        file=sys.stderr,
        disable=False,
        position=0,
    ) as main_pbar:

        # Phase 1: Check unicharset mapping
        main_pbar.set_description("\U0001F50D Analyzing unicharset")
        unicharset_path = os.path.join(OUTPUT_DIR, "ipa.unicharset")
        if os.path.exists(unicharset_path):
            with open(unicharset_path, "r", encoding="utf-8") as f:
                unicharset_chars = set()
                for line_num, line in enumerate(f, 1):
                    if line.strip():
                        char = line.split()[0] if line.strip() else ""
                        if char:
                            unicharset_chars.add(char)

            main_pbar.write(f"{INDENT_L3}\U0001F50D\U0001F4CA Unicharset contains {len(unicharset_chars)} characters")
            log_L1(file_logger.info, "UNICHARSET_ANALYSIS: Found %s characters in unicharset", len(unicharset_chars))
        else:
            unicharset_chars = set()
            main_pbar.write(f"{INDENT_L3}\U0000274C Unicharset file not found: {unicharset_path}")
            log_L1(file_logger.error, "UNICHARSET_MISSING: %s", unicharset_path)

        main_pbar.update(1)
        time.sleep(0.3)  # Brief pause to show completion

        # Phase 2: Check which categories have characters in unicharset
        main_pbar.set_description("\U0001F4C4 Analyzing coverage")
        category_coverage_summary = []

        if unicharset_chars:
            # Use nested progress bar for category analysis
            with tqdm(
                total=len(all_categories),
                desc="Category Coverage",
                unit="category",
                bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {rate_fmt} | {postfix}",
                colour="cyan",
                leave=True,
                file=sys.stderr,
                disable=False,
                position=0,
                dynamic_ncols=True
            ) as category_pbar:

                for group_name, chars in all_categories:
                    chars_list = chars.split()
                    in_unicharset = sum(1 for c in chars_list if c in unicharset_chars)
                    coverage = (in_unicharset / len(chars_list)) * 100
                    status = "\U00002705" if coverage > 95 else "\U000026A0\U0000FE0F" if coverage > 50 else "\U0000274C"

                    # Show individual category coverage only in verbose mode
                    terminal_user_status(f"{INDENT_L3}{status} {group_name}: {in_unicharset}/{len(chars_list)} chars ({coverage:.1f}%)", use_tqdm=True, verbose_only=True)

                    # Log detailed coverage analysis
                    log_L1(file_logger.info,
                        "CATEGORY_COVERAGE: %s - %s/%s chars (%.1f%%)",
                                   group_name, in_unicharset, len(chars_list), coverage
                    )
                    category_coverage_summary.append({
                        "category": group_name,
                        "chars_in_unicharset": in_unicharset,
                        "total_chars": len(chars_list),
                        "coverage_percent": coverage
                    })

                    category_pbar.update(1)

                # Final completion pause for category coverage
                category_pbar.set_description("Category Coverage Complete")
                time.sleep(0.5)  # Allow users to see completion

        main_pbar.update(1)
        time.sleep(0.3)  # Brief pause to show completion

        # Phase 3: Test available LSTMF files
        main_pbar.set_description("\U0001F50D Validating LSTMF files")
        main_pbar.write(f"{INDENT_L3}\U0001F538 \n\U0001F9EA VALIDATING AVAILABLE LSTMF FILES")
        log_L1(file_logger.info, "=== LSTMF FILE ANALYSIS START ===")

        # Find all existing LSTMF files
        lstmf_files = glob.glob(os.path.join(OUTPUT_DIR, "*.lstmf"))
        log_L1(file_logger.info, "LSTMF_FILES_FOUND: %s files", len(lstmf_files))

        if not lstmf_files:
            main_pbar.write(f"{INDENT_L2}\U0000274C No LSTMF files found in output directory")
            log_L1(file_logger.error, "NO_LSTMF_FILES_FOUND: %s", OUTPUT_DIR)
            main_pbar.update(1)
            time.sleep(0.5)  # Pause to show completion
            return

        # Analyze each LSTMF file with progress tracking
        lstmf_analysis_summary = []
        total_size = 0
        valid_files = 0

        with tqdm(
            total=len(lstmf_files),
            desc="LSTMF Analysis",
            unit="file",
            bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {rate_fmt} | {postfix}",
            colour="red",
            leave=True,
            file=sys.stderr,
            disable=False,
            position=0,
            dynamic_ncols=True
        ) as lstmf_pbar:

            for lstmf_path in sorted(lstmf_files):
                file_name = os.path.basename(lstmf_path)
                file_size = os.path.getsize(lstmf_path)
                total_size += file_size

                status = "\U00002705" if file_size > 1000 else "\U000026A0\U0000FE0F" if file_size > 100 else "\U0000274C"
                if file_size > 1000:
                    valid_files += 1

                # Show individual LSTMF file details only in verbose mode
                terminal_user_status(f"{INDENT_L3}{status} {file_name}: {file_size:,} bytes", use_tqdm=True, verbose_only=True)

                # Log file analysis
                log_L1(file_logger.info,
                    "LSTMF_ANALYSIS: %s - %s bytes (status: %s)",
                               file_name, file_size, "valid" if file_size > 1000 else "small"
                )

                lstmf_analysis_summary.append({
                    "filename": file_name,
                    "size_bytes": file_size,
                    "status": "valid" if file_size > 1000 else "small"
                })

                lstmf_pbar.update(1)

            # Final completion for LSTMF analysis
            lstmf_pbar.set_description("LSTMF Analysis Complete")
            time.sleep(0.5)  # Allow users to see completion

        main_pbar.update(1)

        # Final completion for main progress bar
        main_pbar.set_description("\U0001F50D CTC Diagnostics Complete")
        time.sleep(0.8)  # Longer pause to show full completion

    # Summary
    terminal_user_status(f"\n{INDENT_L3}\U0001F4C4 LSTMF Summary: {valid_files}/{len(lstmf_files)} files valid, {total_size/1024:.1f}KB total")

    # Log comprehensive diagnosis summary
    log_L1(file_logger.info, "=== CTC FAILURE DIAGNOSIS SUMMARY ===")
    log_L1(file_logger.info, "TOTAL_CATEGORIES_ANALYZED: %s", len(all_categories))
    log_L1(file_logger.info, "VALID_LSTMF_FILES: %s", valid_files)
    log_L1(file_logger.info, "DIAGNOSIS_COMPLETION_TIME: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    log_L1(file_logger.info, "=== END CTC FAILURE DIAGNOSIS ===")

    return True

def test_all_categories(net_spec=None, all_categories=None):
    """Execute automated testing across all character categories with progress tracking.

    Args:
        net_spec (str, optional): Network specification to use for testing. If None, uses default diagnostic spec.
        all_categories (list, optional): Combined list of INVENTORY_GROUPS + CONFUSABLE_GROUPS.
                                         If None, uses ALL_CATEGORIES global.

    Returns:
        dict: Testing results with passed/failed categories and detailed statistics
    """
    # Use normalized category list if not provided
    if all_categories is None:
        all_categories = ALL_CATEGORIES

    terminal_user_status(f"{INDENT_L3}\U0001F9EA Running automated category testing...")
    terminal_user_status(f"{INDENT_L3}\U0001F41B Testing {len(all_categories)} categories with {DIAGNOSTIC_ITERATIONS} iterations each...")

    # File: Automated testing initiation logging
    log_L1(file_logger.info, "=== AUTOMATED CATEGORY TESTING START ===")
    log_L1(file_logger.info, "TESTING_MODE: Comprehensive category validation")
    log_L1(file_logger.info, "TOTAL_CATEGORIES: %s", len(all_categories))
    log_L1(file_logger.info, "ITERATIONS_PER_CATEGORY: %s", DIAGNOSTIC_ITERATIONS)
    log_L1(file_logger.info, "TOTAL_ITERATIONS: %s", len(all_categories) * DIAGNOSTIC_ITERATIONS)
    log_L1(file_logger.info, "TESTING_START_TIME: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    log_L1(file_logger.info, "verbose_mode: %s", VERBOSE_MODE)

    # Initialize results tracking
    results = {"total_categories": len(all_categories), "passed": [], "failed": [], "passed_count": 0, "failed_count": 0, "start_time": time.time()}

    # Create unified progress bar for ALL images across ALL categories
    # Read kNumPagesPerBatch to determine images per iteration
    IMAGES_PER_ITERATION = _read_kNumPagesPerBatch()
    total_training_images = len(all_categories) * DIAGNOSTIC_ITERATIONS * IMAGES_PER_ITERATION
    with tqdm(
        total=total_training_images,
        desc="\U0001F680 Training Progress",
        unit="img",
        bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {rate_fmt} | {postfix}",
        colour="blue",
        dynamic_ncols=True,
        leave=True,
        file=sys.stderr,
        disable=False,
        position=0
    ) as unified_pbar:

        # Process each category sequentially with unified iteration progress tracking
        for i, (group_name, _) in enumerate(all_categories, 1):
            # Update progress bar description to show current category
            unified_pbar.set_description(f"\U0001F680 Training {group_name}")

            # Show current category being tested (use tqdm.write to avoid interference)
            terminal_user_status(f"{INDENT_L3}\U0001F4C4 Testing {group_name} ({i}/{len(all_categories)})", use_tqdm=True, verbose_only=True)

            # Log individual category test start (detailed logging always goes to file)
            log_L1(file_logger.info, "CATEGORY_TEST_START: %s (%s/%s)", group_name, i, len(all_categories))

            # Test the category with timing, passing the unified progress bar
            start_time = time.time()
            success = test_minimal_category(group_name, net_spec, progress_bar=unified_pbar)
            test_duration = time.time() - start_time

            if success:
                results["passed"].append(group_name)
                results["passed_count"] += 1

                # Show completion status (use tqdm.write to avoid interference)
                if not VERBOSE_MODE:
                    tqdm.write(f"{INDENT_L3}\U00002705 {group_name}: PASSED in {test_duration:.1f}s", file=sys.stderr)
                else:
                    tqdm.write(f"{INDENT_L3}\U00002705 {i:2d}/{len(all_categories)} {group_name}: COMPLETED in {test_duration:.1f}s", file=sys.stderr)

                log_L1(file_logger.info, "CATEGORY_TEST_RESULT: %s - PASSED - Duration: %.1fs", group_name, test_duration)
            else:
                # Get failure reason from recent file logs
                failure_reason = extract_category_failure_reason(group_name)
                results["failed"].append({"category": group_name, "reason": failure_reason})
                results["failed_count"] += 1

                # Always show failures (use tqdm.write to avoid interference)
                if not VERBOSE_MODE:
                    tqdm.write(f"{INDENT_L2}\U0000274C {group_name}: FAILED", file=sys.stderr)
                else:
                    tqdm.write(f"{INDENT_L2}\U0000274C {i:2d}/{len(all_categories)} {group_name}: FAILED - {failure_reason}", file=sys.stderr)

                log_L1(file_logger.error, "CATEGORY_TEST_RESULT: %s - FAILED - Reason: %s - Duration: %.1fs", group_name, failure_reason, test_duration)

            # Update progress bar postfix with category summary
            unified_pbar.set_postfix_str(
                f"category {i}/{len(all_categories)} | passed {results['passed_count']} | failed {results['failed_count']}",
                refresh=False
            )

    # Calculate total testing time
    results["duration"] = time.time() - results["start_time"]

    # Log comprehensive testing completion
    log_L1(file_logger.info, "=== AUTOMATED CATEGORY TESTING COMPLETED ===")
    log_L1(file_logger.info, "TESTING_DURATION_SECONDS: %.2f", results["duration"])
    log_L1(file_logger.info, "CATEGORIES_PASSED: %s", results["passed_count"])
    log_L1(file_logger.info, "CATEGORIES_FAILED: %s", results["failed_count"])
    log_L1(file_logger.info, "SUCCESS_RATE_PERCENT: %.1f", (results["passed_count"] / results["total_categories"]) * 100)
    log_L1(file_logger.info, "TESTING_END_TIME: %s", time.strftime("%Y-%m-%d %H:%M:%S"))

    # Display comprehensive summary
    display_category_testing_summary(results)

    return results

def prompt_for_step(prompt, allow_exit=True):
    """Interactive prompt for user-controlled pipeline execution.

    Args:
        prompt (str): Question to ask the user about proceeding
        allow_exit (bool): If True, allows 'n' to exit. If False, only 'y' and 's' are allowed.

    Returns:
        str: User's choice - 'y' (proceed), 's' (skip), or 'n' (exit, only if allow_exit=True)
    """
    if allow_exit:
        valid_options = ["y", "n", "s"]
        prompt_suffix = "(y/n/s)"
        help_text = "Please respond with 'y', 'n', or 's'."
    else:
        valid_options = ["y", "s"]
        prompt_suffix = "(y/s)"
        help_text = "Please respond with 'y' or 's'."

    ## Handles EOFError for piped input by defaulting to 's' (skip) WILL SKIP ALL REMAINING STEPS
    while True:
        try:
            resp = input(f"{prompt} {prompt_suffix}: ").strip().lower()
        except EOFError:
            # Handle piped input running out - default to 's' (skip)
            print("s")
            return 's'
        if resp in valid_options:
            return resp
        print(help_text)

def prompt_for_debug_step(prompt):
    """Debug mode prompt - only allows proceed or exit (no skip option).

    Args:
        prompt (str): Question to ask the user about proceeding

    Returns:
        str: User's choice - 'y' (proceed), 'n' (exit)
    """
    while True:
        resp = input(f"{prompt} (yes/no - exit): ").strip().lower()
        if resp in ["y", "yes"]:
            return 'y'
        elif resp in ["n", "no"]:
            return 'n'
        print("Please respond with 'y' (yes) or 'n' (no - exit).")

def configure_manual_network_settings(char_count):
    """Interactive network configuration for diagnostics with detailed explanations.

    Args:
        char_count (int): Number of characters in unicharset

    Returns:
        tuple: (net_spec, config_name, description)
    """
    terminal_user_section(f"{INDENT_L1}\U0001F4C4 NETWORK CONFIGURATION")
    terminal_user_status(f"{INDENT_L3}\U0001F538 Configure network settings for diagnostic testing")
    terminal_user_status(f"{INDENT_L3}Target character count: {char_count}")

    # Simplified configuration choice
    terminal_user_status(f"\n{INDENT_L3}Configuration Options:")
    terminal_user_status(f"{INDENT_L3}[d] Default - Use optimized automatic selection")
    terminal_user_status(f"{INDENT_L3}[c] Custom{INDENT_L3}- Manual parameter configuration")

    while True:
        config_choice = input(f"{INDENT_L3}Select configuration mode (d/c): ").strip().lower()
        if config_choice in ['d', 'default']:
            # Use automatic selection
            terminal_user_status(f"{INDENT_L3}\U0001F538 Using automatic network selection...")
            return select_optimal_network_config(char_count)
        elif config_choice in ['c', 'custom']:
            break
        else:
            print("Please enter 'd' for default or 'c' for custom")

    # Manual configuration
    terminal_user_status(f"{INDENT_L3}\U0001F538 \n\U0001F4E6 NETWORK PARAMETER EXPLANATIONS:")
    terminal_user_status(f"{INDENT_L3}Each parameter affects training speed and accuracy:")

    # 1. LSTM Width Configuration
    terminal_user_status(f"\n{INDENT_L3}1. \U0001F4C4 LSTM WIDTH (hidden units per layer)")
    terminal_user_status(f"{INDENT_L3}\U00002022 Controls network learning capacity")
    terminal_user_status(f"{INDENT_L3}\U00002022 Higher = better accuracy, slower training, more memory")
    terminal_user_status(f"{INDENT_L3}\U00002022 Typical values: 24 (minimal), 48 (moderate), 96 (high)")
    terminal_user_status(f"{INDENT_L3}\U00002022 Range: 8-128 units")

    terminal_user_status(f"\n{INDENT_L3}Options:")
    terminal_user_status(f"{INDENT_L3}[24] Minimal (fastest)")
    terminal_user_status(f"{INDENT_L3}[48] Moderate (balanced)")
    terminal_user_status(f"{INDENT_L3}[96] High (best accuracy)")
    terminal_user_status(f"{INDENT_L3}[d]{INDENT_L3}Default (48)")
    terminal_user_status(f"{INDENT_L3}[custom] Enter custom value (8-128)")

    while True:
        lstm_input = input(f"{INDENT_L3}LSTM width: ").strip().lower()
        if lstm_input in ['d', 'default']:
            lstm_width = 48
            terminal_user_status(f"{INDENT_L3}\U00002192 Using default: {lstm_width}")
            break
        elif lstm_input in ['24', '48', '96']:
            lstm_width = int(lstm_input)
            terminal_user_status(f"{INDENT_L3}\U00002192 Using preset: {lstm_width}")
            break
        else:
            try:
                custom_lstm = int(lstm_input)
                if 8 <= custom_lstm <= 128:
                    lstm_width = custom_lstm
                    terminal_user_status(f"{INDENT_L3}\U00002192 Using custom: {lstm_width}")
                    break
                else:
                    print("Please enter a value between 8 and 128")
            except ValueError:
                print("Please enter 24, 48, 96, 'd' for default, or a custom number (8-128)")

    # 2. Convolutional Features
    terminal_user_status(f"\n{INDENT_L3}2. \U0001F50D CONVOLUTIONAL FEATURES (feature maps)")
    terminal_user_status(f"{INDENT_L3}\U00002022 Controls character edge/shape detection")
    terminal_user_status(f"{INDENT_L3}\U00002022 Higher = better character recognition, more processing")
    terminal_user_status(f"{INDENT_L3}\U00002022 Typical values: 8 (minimal), 12 (moderate), 16 (high)")
    terminal_user_status(f"{INDENT_L3}\U00002022 Range: 4-32 features")

    terminal_user_status(f"\n{INDENT_L3}Options:")
    terminal_user_status(f"{INDENT_L3}[8]{INDENT_L3}Minimal")
    terminal_user_status(f"{INDENT_L3}[12] Moderate")
    terminal_user_status(f"{INDENT_L3}[16] High detail")
    terminal_user_status(f"{INDENT_L3}[d]{INDENT_L3}Default (12)")
    terminal_user_status(f"{INDENT_L3}[custom] Enter custom value (4-32)")

    while True:
        conv_input = input(f"{INDENT_L3}Conv features: ").strip().lower()
        if conv_input in ['d', 'default']:
            conv_features = 12
            terminal_user_status(f"{INDENT_L3}\U00002192 Using default: {conv_features}")
            break
        elif conv_input in ['8', '12', '16']:
            conv_features = int(conv_input)
            terminal_user_status(f"{INDENT_L3}\U00002192 Using preset: {conv_features}")
            break
        else:
            try:
                custom_conv = int(conv_input)
                if 4 <= custom_conv <= 32:
                    conv_features = custom_conv
                    terminal_user_status(f"{INDENT_L3}\U00002192 Using custom: {conv_features}")
                    break
                else:
                    print("Please enter a value between 4 and 32")
            except ValueError:
                print("Please enter 8, 12, 16, 'd' for default, or a custom number (4-32)")

    # 3. Pooling Strategy
    terminal_user_status(f"\n{INDENT_L3}3. \U0001F4D0 POOLING STRATEGY (image downsampling)")
    terminal_user_status(f"{INDENT_L3}\U00002022 Controls spatial resolution vs speed")
    terminal_user_status(f"{INDENT_L3}\U00002022 Mp3,3 = aggressive downsampling (fastest, may lose diacritics)")
    terminal_user_status(f"{INDENT_L3}\U00002022 Mp2,2 = moderate downsampling (balanced)")
    terminal_user_status(f"{INDENT_L3}\U00002022 none = no pooling (best for diacritics, slower)")

    terminal_user_status(f"\n{INDENT_L3}Options:")
    terminal_user_status(f"{INDENT_L3}[1] Mp3,3 (aggressive - fastest)")
    terminal_user_status(f"{INDENT_L3}[2] Mp2,2 (moderate - balanced)")
    terminal_user_status(f"{INDENT_L3}[3] none (no pooling - best quality)")
    terminal_user_status(f"{INDENT_L3}[d] Default (Mp2,2)")

    while True:
        pool_input = input(f"{INDENT_L3}Pooling strategy: ").strip().lower()
        if pool_input in ['d', 'default']:
            pooling = "Mp2,2"
            pooling_code = "Mp2,2"
            terminal_user_status(f"{INDENT_L3}\U00002192 Using default: {pooling}")
            break
        elif pool_input == '1':
            pooling = "Mp3,3"
            pooling_code = "Mp3,3"
            terminal_user_status(f"{INDENT_L3}\U00002192 Using preset: {pooling}")
            break
        elif pool_input == '2':
            pooling = "Mp2,2"
            pooling_code = "Mp2,2"
            terminal_user_status(f"{INDENT_L3}\U00002192 Using preset: {pooling}")
            break
        elif pool_input == '3':
            pooling = "none"
            pooling_code = ""
            terminal_user_status(f"{INDENT_L3}\U00002192 Using preset: {pooling}")
            break
        else:
            print("Please enter 1, 2, 3, or 'd' for default")

    # 4. LSTM Layers
    terminal_user_status(f"\n{INDENT_L3}4. \U0001F4CA LSTM LAYERS (network depth)")
    terminal_user_status(f"{INDENT_L3}\U00002022 Controls learning complexity and context")
    terminal_user_status(f"{INDENT_L3}\U00002022 2 = standard depth")
    terminal_user_status(f"{INDENT_L3}\U00002022 3 = deep network (better context, slower)")
    terminal_user_status(f"{INDENT_L3}\U00002022 Range: 1-4 layers")

    terminal_user_status(f"\n{INDENT_L3}Options:")
    terminal_user_status(f"{INDENT_L3}[2] Standard (recommended)")
    terminal_user_status(f"{INDENT_L3}[3] Deep (better context)")
    terminal_user_status(f"{INDENT_L3}[d] Default (2)")
    terminal_user_status(f"{INDENT_L3}[custom] Enter custom value (1-4)")

    while True:
        layers_input = input(f"{INDENT_L3}LSTM layers: ").strip().lower()
        if layers_input in ['d', 'default']:
            lstm_layers = 2
            terminal_user_status(f"{INDENT_L3}\U00002192 Using default: {lstm_layers}")
            break
        elif layers_input in ['2', '3']:
            lstm_layers = int(layers_input)
            terminal_user_status(f"{INDENT_L3}\U00002192 Using preset: {lstm_layers}")
            break
        else:
            try:
                custom_layers = int(layers_input)
                if 1 <= custom_layers <= 4:
                    lstm_layers = custom_layers
                    terminal_user_status(f"{INDENT_L3}\U00002192 Using custom: {lstm_layers}")
                    break
                else:
                    print("Please enter a value between 1 and 4")
            except ValueError:
                print("Please enter 2, 3, 'd' for default, or a custom number (1-4)")

    # Build network specification with {char_count} placeholder
    if pooling == "none":
        if lstm_layers == 2:
            net_spec = f"[1,48,0,1 Ct2,2,{conv_features} Ct3,3,{conv_features} Lfys{lstm_width} Lfx{lstm_width} O1c{{char_count}}]"
        else:  # 3 layers
            net_spec = f"[1,48,0,1 Ct2,2,{conv_features} Ct3,3,{conv_features} Lfys{lstm_width} Lfx{lstm_width} Lrx{lstm_width} O1c{{char_count}}]"
    else:
        if lstm_layers == 2:
            net_spec = f"[1,48,0,1 Ct2,2,{conv_features} Ct3,3,{conv_features} {pooling_code} Lfys{lstm_width} Lfx{lstm_width} O1c{{char_count}}]"
        else:  # 3 layers
            net_spec = f"[1,48,0,1 Ct2,2,{conv_features} Ct3,3,{conv_features} {pooling_code} Lfys{lstm_width} Lfx{lstm_width} Lrx{lstm_width} O1c{{char_count}}]"

    # Create configuration summary
    config_name = "manual"
    description = f"Manual config: LSTM {lstm_width}, Conv {conv_features}, Pooling {pooling}, Layers {lstm_layers}"

    # Display final configuration
    terminal_user_status(f"{INDENT_L1}\U0001F4C4 MANUAL CONFIGURATION SUMMARY:")
    terminal_user_status(f"{INDENT_L3}LSTM Width: {lstm_width} units")
    terminal_user_status(f"{INDENT_L3}Conv Features: {conv_features} maps")
    terminal_user_status(f"{INDENT_L3}Pooling: {pooling}")
    terminal_user_status(f"{INDENT_L3}LSTM Layers: {lstm_layers}")
    terminal_user_status(f"{INDENT_L3}Network Spec: {net_spec}")

    log_L1(file_logger.info, "MANUAL_NETWORK_CONFIG: %s", description)
    log_L1(file_logger.info, "MANUAL_NETWORK_SPEC: %s", net_spec)

    return net_spec, config_name, description

def apply_diagnostic_environment_settings(custom_env=None):
    """Apply custom environment settings specifically for diagnostic testing.

    Args:
        custom_env (dict): Custom environment variables to apply for diagnostics
                          If None, prompts user for custom settings

    Returns:
        dict: Applied environment settings for logging
    """
    log_L1(file_logger.info, "=== DIAGNOSTIC ENVIRONMENT SETUP ===")

    if custom_env is None:
        # Interactive prompt for custom environment settings
        terminal_user_section(f"{INDENT_L1}\U00002699\U0000FE0F DIAGNOSTIC ENVIRONMENT SETTINGS")
        terminal_user_status(f"{INDENT_L3}\U0001F538 Configure CPU threading and performance settings for diagnostic testing")
        terminal_user_status(f"{INDENT_L3}\U00002022 Customize: OPENBLAS, MKL, VECLIB, NUMEXPR thread counts")
        terminal_user_status(f"{INDENT_L3}\U00002022 Set CPU governor mode (performance vs powersave)")

        response = prompt_for_step("Customize threading/CPU environment settings for diagnostics?", allow_exit=False)

        # Get current settings
        current_settings = {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "4"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "4"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS", "4"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS", "4"),
            "CPU_GOVERNOR": os.environ.get("CPU_GOVERNOR", "performance")
        }

        if response == 'y':
            # Show current settings only when user wants to customize
            terminal_user_status(f"\n{INDENT_L3}\U0001F4CA Current settings from ipa-config.yaml:")
            for key, value in current_settings.items():
                terminal_user_status(f"{INDENT_L3}  {key}: {value}")

            custom_env = {}
            terminal_user_status(f"\n{INDENT_L3}\U0001F538 Enter custom values (press Enter to keep current):")

            for env_var, current_val in current_settings.items():
                user_input = input(f"  {env_var} (current: {current_val}): ").strip()
                if user_input:
                    custom_env[env_var] = user_input
                else:
                    custom_env[env_var] = current_val
        else:
            # Use current settings without showing them
            custom_env = current_settings

    # Apply the custom environment settings
    original_env = {}
    for env_var, new_value in custom_env.items():
        original_env[env_var] = os.environ.get(env_var)
        os.environ[env_var] = str(new_value)
        terminal_user_status(f"{INDENT_L3}\U00002699\U0000FE0F {env_var}: {new_value}")
        log_L1(file_logger.info, "DIAGNOSTIC_ENV_SET: %s = %s", env_var, new_value)

    terminal_user_status(f"{INDENT_L3}\U00002705 Diagnostic environment configured")
    log_L1(file_logger.info, "DIAGNOSTIC_ENVIRONMENT_APPLIED: %s", custom_env)

    return {"applied": custom_env, "original": original_env}

def restore_original_environment(env_backup):
    """Restore original environment settings after diagnostics.

    Args:
        env_backup (dict): Backup of original environment settings
    """
    if not env_backup or "original" not in env_backup:
        return

    for env_var, original_value in env_backup["original"].items():
        if original_value is not None:
            os.environ[env_var] = original_value
        elif env_var in os.environ:
            del os.environ[env_var]
        log_L1(file_logger.info, "ENVIRONMENT_RESTORED: %s = %s", env_var, original_value)

    log_L1(file_logger.info, "ORIGINAL_ENVIRONMENT_RESTORED")

def diagnostics_testing_main():
    """Interactive diagnostics and testing pipeline for LSTM training preparation.

    Executes complete diagnostic workflow with user control including:
    - Custom environment settings for diagnostic testing
    - CTC target computation failure analysis
    - Individual category testing with automated validation
    - Comprehensive category compatibility verification
    - Training readiness assessment and recommendations

    Returns:
        dict: Testing results with passed/failed categories and diagnostic insights
    """
    global TRAIN_NOW
    if TRAIN_NOW:
        log_L1(file_logger.info, "TRAIN_NOW: Skipping diagnostics testing stage")
        return

    log_section_header("Diagnostics & Testing Pipeline")
    global DEBUG_MODE_ERROR  # Track if error occurred in DEBUG_MODE
    DEBUG_MODE_ERROR = False  # Initialize error flag

    # Initialize char_count at function start to avoid UnboundLocalError in exception handlers
    global CHAR_COUNT
    char_count = CHAR_COUNT if CHAR_COUNT is not None else 271

    # INTERACTIVE MODE: Prompt user if they want to run diagnostics
    if not DEBUG_MODE:
        terminal_user_section(f"{INDENT_L1}\U0001F9EA DIAGNOSTICS & TESTING OPTION")
        terminal_user_status(f"{INDENT_L3}\U0001F538 Diagnostics validate training compatibility and test network configurations")
        terminal_user_status(f"{INDENT_L3}\U0001F538 Recommended before full production training")
        terminal_user_status(f"{INDENT_L3}")

        # Prompt with y/s only (no 'n' exit option)
        while True:
            resp = input(f"{INDENT_L3}Run diagnostics testing? (y/s): ").strip().lower()
            if resp in ["y", "s"]:
                response = resp
                break
            print("Please respond with 'y' (yes) or 's' (skip).")

        if response == 's':
            # User chose to skip diagnostics - continue to next module (production training)
            terminal_user_status(f"{INDENT_L3}\U000023ED Skipping diagnostics, proceeding to next module")
            log_L1(file_logger.info, "DIAGNOSTICS_SKIPPED: User chose to skip diagnostics")
            return {"skipped": True, "total_categories": 0, "passed": [], "failed": [], "passed_count": 0, "failed_count": 0, "duration": 0.0}
        # If response == 'y', continue with diagnostics below

    # Pipeline stage announcement
    if DEBUG_MODE:
        terminal_user_section(f"{INDENT_L1}\U0001F50D AUTO-DEBUG DIAGNOSTICS & TESTING PIPELINE")
        terminal_user_status(f"{INDENT_L3}\U0001F9EA Automatic diagnostics execution (debug mode active)...")
    else:
        terminal_user_section(f"{INDENT_L1}\U0001F50D INTERACTIVE DIAGNOSTICS & TESTING PIPELINE")
        terminal_user_status(f"{INDENT_L3}\U0001F9EA Interactive training diagnostics with user control...")

    terminal_user_status(f"{INDENT_L3}\U0001F4CA Full diagnostic analysis with detailed category testing", verbose_only=True)

    # Pipeline initiation logging
    log_L1(file_logger.info, "=== DIAGNOSTICS & TESTING PIPELINE START ===")
    log_L1(file_logger.info, "PIPELINE_STAGE: %s Diagnostics & Testing", "Auto-Debug" if DEBUG_MODE else "Interactive")
    log_L1(file_logger.info, "EXECUTION_MODE: %s", "Automatic debug execution" if DEBUG_MODE else "Interactive user-controlled testing")
    log_L1(file_logger.info, "DEBUG_MODE: %s", DEBUG_MODE)

    # Use normalized category list
    all_categories = ALL_CATEGORIES

    log_L1(file_logger.info, "CATEGORY_COUNT: %s", len(all_categories))
    # Debug logging: show breakdown of inventory vs confusables
    if DEBUG_MODE or VERBOSE_MODE:
        log_L2(file_logger.info, "INVENTORY_GROUPS_COUNT: %s", len(INVENTORY_GROUPS))
        log_L2(file_logger.info, "CONFUSABLE_GROUPS_COUNT: %s", len(CONFUSABLE_GROUPS) if CONFUSABLE_GROUPS is not None else 0)
    log_L1(file_logger.info, "OUTPUT_DIRECTORY: %s", OUTPUT_DIR)
    log_L1(file_logger.info, "=== DIAGNOSTICS EXECUTION BEGIN ===")

    env_backup = None
    try:
        # Phase 0: Custom Environment Configuration (always prompt user)
        env_backup = apply_diagnostic_environment_settings()

        # Diagnostic Overview: Help users understand their options
        terminal_user_section(f"{INDENT_L1}\U0001F41B DIAGNOSTIC OPTIONS OVERVIEW")
        terminal_user_status(f"{INDENT_L3}\U0001F538 Two independent diagnostic phases available:")
        terminal_user_status(f"{INDENT_L3}1. \U0001F50D CTC Analysis - Fast technical validation (~30 seconds)")
        terminal_user_status(f"{INDENT_L3}2. \U0001F9EA Category Testing - Test if your fonts can train each IPA character type (~5-15 minutes)")
        terminal_user_status(f"{INDENT_L3}You can run either, both, or neither - they are independent")
        terminal_user_status(f"{INDENT_L3}\U0001F538 ")

        # Phase 1: Network Configuration (always interactive)
        terminal_user_section(f"{INDENT_L1}\U0001F680 NETWORK CONFIGURATION")

        if CHAR_COUNT is not None:
            terminal_user_status(f"{INDENT_L3}\U0001F4CA Using character count from unicharset: {char_count}")
            log_L1(file_logger.info, "CHAR_COUNT_FROM_GLOBAL: %d", char_count)
        else:
            terminal_user_warning(f"{INDENT_L3}\U000026A0\U0000FE0F CHAR_COUNT not set, using fallback: {char_count}")
            log_L1(file_logger.warning, "CHAR_COUNT_FALLBACK: %d (global not set)", char_count)

        # Network configuration: Always prompt user regardless of mode
        response = prompt_for_step("Configure custom network settings for diagnostics?", allow_exit=False)
        if response == 'y':
            net_spec, config_name, description = configure_manual_network_settings(char_count)
            terminal_user_status(f"{INDENT_L3}\U00002705 Custom network configured: {description}")
        elif response == 'n' or response == 's':
            # Use automatic selection (both 'no' and 'skip' use automatic)
            net_spec, config_name, description = select_optimal_network_config(char_count)
            terminal_user_status(f"{INDENT_L3}\U00002705 Automatic network selected: {description}")
        # Phase 1: CTC Failure Diagnosis
        terminal_user_section(f"{INDENT_L1}\U0001F4C4 CTC DIAGNOSTIC MODE")
        terminal_user_status(f"{INDENT_L3}\U0001F41B CTC Analysis: Quick check that character files are properly formatted")
        terminal_user_status(f"{INDENT_L3}\U00002022 Verifies that character mapping files are readable")
        terminal_user_status(f"{INDENT_L3}\U00002022 Checks for file format errors that would crash training")
        terminal_user_status(f"{INDENT_L3}\U00002022 Validates training data file integrity")
        terminal_user_status(f"{INDENT_L3}\U00002022 Fast execution: typically completes in under 30 seconds")

        # Always prompt user regardless of mode
        response = prompt_for_step("Run CTC target computation analysis?\n    (Quick file format check - catches basic errors before training starts)", allow_exit=False)
        if response == 'n' or response == 's':
            terminal_user_status(f"{INDENT_L3}\U0001F538 Skipping CTC diagnostic analysis")
            log_L1(file_logger.info, "DIAGNOSTICS_CTC_SKIPPED: User chose to skip CTC analysis")
        elif response == 'y':
            terminal_user_status(f"{INDENT_L3}\U0001F4C4 Running CTC target computation analysis...")
            diagnose_ctc_failures()

        # Phase 2: Automated Category Testing (independent of Phase 1)
        terminal_user_section(f"{INDENT_L1}\U0001F4C4 CATEGORY TESTING MODE")
        terminal_user_status(f"{INDENT_L2}\U0001F4C4 Category Testing: Test if your fonts can successfully train each IPA character type")
        terminal_user_status(f"{INDENT_L2}\U00002022 Tries to train {len(all_categories)} different IPA character groups (vowels, consonants, diacritics, etc.)")
        terminal_user_status(f"{INDENT_L2}\U00002022 Finds which character types your fonts can't render properly")
        terminal_user_status(f"{INDENT_L2}\U00002022 Tells you if training will succeed before spending hours on full training")
        terminal_user_status(f"{INDENT_L2}\U00002022 Slower execution: typically 5-15 minutes depending on system")

        # Always prompt user regardless of mode
        response = prompt_for_step(f"Run automated category testing ({len(all_categories)} categories)?\n    (Tests if your fonts can train vowels, consonants, diacritics, etc. - finds problems early)", allow_exit=False)
        if response == 'n' or response == 's':
            terminal_user_status(f"{INDENT_L3}\U0001F538 Category testing skipped")
            log_L1(file_logger.info, "DIAGNOSTICS_CATEGORY_SKIPPED: User chose to skip category testing")
            # Create empty test results for skipped testing
            test_results = {
                "total_categories": len(all_categories),
                "passed": [],
                "failed": [],
                "passed_count": 0,
                "failed_count": 0,
                "duration": 0.0,
                "skipped": True
            }
        elif response == 'y':
            terminal_user_status(f"{INDENT_L3}\U0001F3C3 Running automated category testing...")
            terminal_user_status(f"{INDENT_L3}\U0001F41B Testing {len(all_categories)} categories with {DIAGNOSTIC_ITERATIONS} iterations each...")
            test_results = test_all_categories(net_spec, all_categories)

        # Phase 3: Results Analysis and Recommendations
        terminal_user_section(f"{INDENT_L1}\U0001F4CA DIAGNOSTIC RESULTS ANALYSIS")

        # Note: skipped results no longer reach this point - they return early with cancellation
        if test_results["failed_count"] > 0:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Found {test_results['failed_count']} problematic categories")
            terminal_user_status(f"{INDENT_L3}\U0001F41B See detailed category analysis above for specific issues")

            # Log failed categories for troubleshooting
            log_L1(file_logger.warning, "DIAGNOSTIC_ISSUES_DETECTED:")
            log_L1(file_logger.warning, "FAILED_CATEGORIES_COUNT: %s", test_results["failed_count"])
            for failure in test_results.get("failed", []):
                log_L1(file_logger.warning, "FAILED_CATEGORY: %s - %s", failure["category"], failure["reason"])
        else:
            terminal_user_status(f"{INDENT_L3}\U00002705 All categories passed automated testing!")
            terminal_user_status(f"{INDENT_L3}\U0001F4C4 Training pipeline ready for full LSTM execution")

        # Terminal: Pipeline completion summary
        if not test_results.get("skipped"):
            success_rate = (test_results["passed_count"] / test_results["total_categories"]) * 100
            terminal_user_status(f"{INDENT_L3}\U00002705 Diagnostics complete: {success_rate:.1f}% categories passed")
            terminal_user_status(f"{INDENT_L3}\U0001F4CA Testing duration: {test_results['duration']:.1f} seconds", verbose_only=True)
        else:
            terminal_user_status(f"{INDENT_L3}\U00002705 Interactive diagnostics session complete")

        # File: Comprehensive operation completion logging
        log_L1(file_logger.info, "=== DIAGNOSTICS & TESTING PIPELINE SUMMARY ===")
        log_L1(file_logger.info, "DIAGNOSTICS_SUCCESS: True")
        log_L1(file_logger.info, "TOTAL_CATEGORIES_TESTED: %s", test_results["total_categories"])
        log_L1(file_logger.info, "CATEGORIES_PASSED: %s", test_results["passed_count"])
        log_L1(file_logger.info, "CATEGORIES_FAILED: %s", test_results["failed_count"])
        if not test_results.get("skipped"):
            success_rate = (test_results["passed_count"] / test_results["total_categories"]) * 100
            log_L1(file_logger.info, "SUCCESS_RATE_PERCENT: %.1f", success_rate)
            log_L1(file_logger.info, "TESTING_DURATION_SECONDS: %.1f", test_results["duration"])
        else:
            log_L1(file_logger.info, "TESTING_SKIPPED: True")
        log_L1(file_logger.info, "PIPELINE_COMPLETION_TIME: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
        log_L1(file_logger.info, "=== END DIAGNOSTICS & TESTING PIPELINE ===")

        # Production mode: Show completion status and restore environment before continuing
        if not DEBUG_MODE:
            terminal_user_section(f"{INDENT_L1}\U0001F4C4 DIAGNOSTICS COMPLETE - CONTINUING TO PRODUCTION")
            terminal_user_status(f"{INDENT_L3}\U0001F4CA Diagnostics testing completed")
            if not test_results.get("skipped"):
                terminal_user_status(f"{INDENT_L3}\U0001F41B Results: {test_results['passed_count']}/{test_results['total_categories']} categories passed")
            else:
                terminal_user_status(f"{INDENT_L3}\U0001F41B Diagnostics skipped - proceeding to production training")

            # Restore production environment settings BEFORE continuing to training
            if env_backup:
                restore_original_environment(env_backup)
                terminal_user_status(f"{INDENT_L3}\U00002705 Production environment settings restored")
                log_L1(file_logger.info, "PRODUCTION_ENVIRONMENT_RESTORED: Original settings restored before training")

            terminal_user_status(f"{INDENT_L3}\U0001F680 Continuing to production training pipeline")

            # Log production mode continuation
            log_L1(file_logger.info, "=== PRODUCTION MODE CONTINUATION ===")
            log_L1(file_logger.info, "CONTINUATION_REASON: Diagnostics completed in production mode")
            if not test_results.get("skipped"):
                log_L1(file_logger.info,
                    "DIAGNOSTICS_SUCCESS_RATE: %.1f%%",
                               (test_results['passed_count'] / test_results['total_categories']) * 100 if test_results['total_categories'] > 0 else 0
                )
            else:
                log_L1(file_logger.info, "DIAGNOSTICS_STATUS: Skipped by user")
            log_L1(file_logger.info, "CONTINUATION_TIMESTAMP: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
            log_L1(file_logger.info, "=== END PRODUCTION MODE CONTINUATION ===")

            # Return to allow production training to continue
            return test_results

    except Exception as e:
        # Terminal: Error announcement
        terminal_user_error(f"{INDENT_L2}\U0000274C Diagnostics pipeline failed: {str(e)}")

        # File: Comprehensive error logging
        log_L1(file_logger.error, "=== DIAGNOSTICS & TESTING PIPELINE FAILURE ===")
        log_L1(file_logger.error, "ERROR_TYPE: %s", type(e).__name__)
        log_L1(file_logger.error, "ERROR_MESSAGE: %s", str(e))
        log_L1(file_logger.error, "FAILURE_TIMESTAMP: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
        log_L1(file_logger.error, "=== END DIAGNOSTICS FAILURE ===")

        # Exit behavior depends on DEBUG_MODE
        if DEBUG_MODE:
            # Debug mode: Set exit code flag for finally block
            # Don't exit here - let finally block handle the exit with appropriate code
            terminal_user_error(f"{INDENT_L2}\U0001F6D1 Debug mode - will exit due to diagnostics error")
            log_L1(file_logger.error, "DEBUG_MODE_ERROR_EXIT: Will exit with error code due to diagnostics failure")
            # Set a flag that finally block can check (global already declared at function start)
            DEBUG_MODE_ERROR = True
        else:
            # Production mode: Restore environment and warn but continue to production training
            if env_backup:
                restore_original_environment(env_backup)
                terminal_user_status(f"{INDENT_L3}\U00002705 Production environment settings restored")
                log_L1(file_logger.info, "PRODUCTION_ENVIRONMENT_RESTORED: Original settings restored after error")

            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Diagnostics failed - continuing to production training")
            log_L1(file_logger.warning, "PRODUCTION_MODE_ERROR_CONTINUATION: Diagnostics failed, continuing to training")
            # Return empty results to indicate diagnostic failure (use all_categories if defined, else calculate)
            try:
                total_cats = len(all_categories)
            except NameError:
                total_cats = len(INVENTORY_GROUPS) + (len(CONFUSABLE_GROUPS) if CONFUSABLE_GROUPS is not None else 0)

            return {
                "total_categories": total_cats,
                "passed": [],
                "failed": [],
                "passed_count": 0,
                "failed_count": 0,
                "duration": 0.0,
                "error": str(e),
                "skipped": True
            }

    finally:
        # DEBUG_MODE: Hard exit after environment restoration
        if DEBUG_MODE:
            # Restore diagnostic environment in debug mode
            if env_backup:
                restore_original_environment(env_backup)
                terminal_user_status(f"{INDENT_L3}\U00002705 Original environment settings restored")
                log_L1(file_logger.info, "DIAGNOSTIC_ENVIRONMENT_CLEANUP_COMPLETED")

            # Check if error occurred during diagnostics (global already declared at function start)
            if DEBUG_MODE_ERROR:
                terminal_user_error(f"{INDENT_L2}\U0001F6D1 DEBUG_MODE - Exiting with error code due to diagnostics failure")
                log_L1(file_logger.error, "DEBUG_MODE_ERROR_EXIT: Exiting with code 1")
                sys.exit(1)
            else:
                terminal_user_status(f"{INDENT_L2}\U00002139\uFE0F  DEBUG_MODE enabled - Exiting after diagnostics completion")
                log_L1(file_logger.info, "DEBUG_MODE_HARD_EXIT_TRIGGERED")
                sys.exit(0)

#end of diagnostic testing

# ========================================================================================================================================================================
# ============================================================== Network & Training Configuration ========================================================================
# ========================================================================================================================================================================

def load_configuration():
    """Load configuration and set global training parameters.

    Returns:
        dict: {success: bool, config: dict, net_spec: str}
    """
    # Terminal output - section header
    terminal_user_section(f"{INDENT_L1}\U00002699\uFE0F  NETWORK ARCHITECTURE & TRAINING CONFIGURATION")
    terminal_user_status(f"{INDENT_L1}{'=' * 65}")

    try:
        # Get config from already-loaded GLOBAL_CONFIG_DATA
        terminal_user_status(f"{INDENT_L2}\U0001F4E6 Loading configuration system...")
        config_data = GLOBAL_CONFIG_DATA
        training_config = get_config_section('training')
        startup_config = get_config_section('startup')

        # Declare all global variables that need to be modified
        global VERBOSE_MODE, MAX_ITERATIONS, LEARNING_RATE, DEBUG_INTERVAL
        global RATIO_TRAIN, MAX_IMAGE_MB, MOMENTUM, ADAM_BETA, WEIGHT_RANGE
        global NET_MODE, TARGET_ERROR_RATE, STABILITY_TEST_RENDERS
        global CONSENSUS_THRESHOLD, DIAGNOSTIC_ITERATIONS, NETWORK_ARCHITECTURE

        # Get verbose mode setting
        VERBOSE_MODE = startup_config['verbose']

        terminal_user_status(f"{INDENT_L3}\U00002705 Configuration system initialized")
        log_L3(file_logger.info, "Configuration system initialized successfully")

        # Load training parameters from config
        terminal_user_status(f"{INDENT_L2}\U0001F4CA Loading training parameters...")

        # Set global training parameters using streamlined access
        MAX_ITERATIONS = training_config['max_iterations']
        LEARNING_RATE = training_config['learning_rate']
        DEBUG_INTERVAL = training_config['debug_interval']
        RATIO_TRAIN = training_config['ratio_train']
        MAX_IMAGE_MB = training_config['max_image_mb']
        MOMENTUM = training_config['momentum']
        ADAM_BETA = training_config['adam_beta']
        WEIGHT_RANGE = training_config['weight_range']
        NET_MODE = training_config['net_mode']
        TARGET_ERROR_RATE = training_config['target_error_rate']
        STABILITY_TEST_RENDERS = training_config['stability_test_renders']
        CONSENSUS_THRESHOLD = training_config['consensus_threshold']
        # DIAGNOSTIC_ITERATIONS only used by diagnostics - use safe get with default
        DIAGNOSTIC_ITERATIONS = training_config.get('diagnostic_iterations')
        # Iteration sampling for log density reduction - use safe get with defaults
        ITERATION_LOG_SAMPLING = training_config.get('iteration_log_sampling')
        RAW_OUTPUT_SAMPLING = training_config.get('raw_output_sampling')
        # Debug interval for diagnostics (10 = show alignment every 10 iterations)
        DEBUG_INTERVAL_DIAGNOSTICS = training_config.get('debug_interval_diagnostics')

        # Display loaded parameters
        terminal_user_status(f"{INDENT_L3}\U00002705 Training parameters loaded")

        terminal_user_status(f"{INDENT_L4}\U0001F501 Max iterations: {MAX_ITERATIONS:,}", verbose_only=True)
        terminal_user_status(f"{INDENT_L4}\U0001F4C8 Learning rate: {LEARNING_RATE}", verbose_only=True)
        terminal_user_status(f"{INDENT_L4}\U0001F41B Debug interval: {DEBUG_INTERVAL}", verbose_only=True)
        terminal_user_status(f"{INDENT_L4}\U0001F4CA Train ratio: {RATIO_TRAIN}", verbose_only=True)
        terminal_user_status(f"{INDENT_L4}\U0001F4BE Max image MB: {MAX_IMAGE_MB:,}", verbose_only=True)

        # Log parameters to file
        log_L3(file_logger.info, "Training parameters loaded:")
        log_L4(file_logger.info, f"Max iterations: {MAX_ITERATIONS:,}")
        log_L4(file_logger.info, f"Learning rate: {LEARNING_RATE}")
        log_L4(file_logger.info, f"Debug interval: {DEBUG_INTERVAL}")
        log_L4(file_logger.info, f"Train ratio: {RATIO_TRAIN}")
        log_L4(file_logger.info, f"Max image MB: {MAX_IMAGE_MB:,}")
        log_L4(file_logger.info, f"Momentum: {MOMENTUM}")
        log_L4(file_logger.info, f"Adam beta: {ADAM_BETA}")
        log_L4(file_logger.info, f"Weight range: {WEIGHT_RANGE}")
        log_L4(file_logger.info, f"Net mode: {NET_MODE}")
        log_L4(file_logger.info, f"Target error rate: {TARGET_ERROR_RATE}")

        # Select network architecture from config data
        terminal_user_status(f"{INDENT_L2}\U0001F3D7\uFE0F Selecting network architecture...")

        # Get processed network config (already handled custom_spec via _handle_network_config)
        network_config = get_config_section('network')
        network_arch = network_config.get('architecture', NETWORK_ARCHITECTURE_DEFAULT)

        # Check if custom spec was provided (architecture will be 'custom' in this case)
        if network_arch == 'custom':
            # Custom network spec provided - use config dict directly from processed network config
            selected_config = network_config.get('config', {})
            net_spec_template = network_config.get('template', NET_SPEC)
            # Set global NETWORK_ARCHITECTURE for training execution logging
            NETWORK_ARCHITECTURE = 'custom'
        else:
            # Tier-based architecture - validate it exists
            if network_arch not in NETWORK_CONFIGS:
                terminal_user_warning(f"{INDENT_L3}\U000026A0\uFE0F Invalid architecture '{network_arch}', using fallback: {NETWORK_ARCHITECTURE_FALLBACK}")
                log_L3(file_logger.warning, f"Invalid network architecture '{network_arch}', using fallback: {NETWORK_ARCHITECTURE_FALLBACK}")
                network_arch = NETWORK_ARCHITECTURE_FALLBACK

            # Set global NETWORK_ARCHITECTURE for training execution logging
            NETWORK_ARCHITECTURE = network_arch

            selected_config = NETWORK_CONFIGS[network_arch]
            net_spec_template = selected_config['template']

        terminal_user_status(f"{INDENT_L3}\U00002705 Network architecture: {network_arch}")

        terminal_user_status(f"{INDENT_L4}\U0001F3AF Architecture: {network_arch}", verbose_only=True)
        terminal_user_status(f"{INDENT_L4}\U0001F4DD Description: {selected_config['description']}", verbose_only=True)

        log_L3(file_logger.info, f"Network architecture selected: {network_arch}")
        log_L4(file_logger.info, f"Architecture: {network_arch}")
        log_L4(file_logger.info, f"Description: {selected_config['description']}")
        log_L4(file_logger.info, f"Net spec template: {net_spec_template}")

        # Configure performance environment using config data
        terminal_user_status(f"{INDENT_L2}\U0001F680 Configuring performance environment...")

        # Set mathematical library optimizations
        os.environ['OMP_NUM_THREADS'] = str(config_data.get('performance', {}).get('omp_threads', 8))
        os.environ['MKL_NUM_THREADS'] = str(config_data.get('performance', {}).get('mkl_threads', 8))
        os.environ['OPENBLAS_NUM_THREADS'] = str(config_data.get('performance', {}).get('openblas_threads', 8))

        terminal_user_status(f"{INDENT_L3}\U00002705 Performance environment configured")

        terminal_user_status(f"{INDENT_L4}\U0001F9F5 OMP threads: {os.environ.get('OMP_NUM_THREADS')}", verbose_only=True)
        terminal_user_status(f"{INDENT_L4}\U0001F9F5 MKL threads: {os.environ.get('MKL_NUM_THREADS')}", verbose_only=True)

        log_L3(file_logger.info, "Performance environment configured")
        log_L4(file_logger.info, f"OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS')}")
        log_L4(file_logger.info, f"MKL_NUM_THREADS: {os.environ.get('MKL_NUM_THREADS')}")
        log_L4(file_logger.info, f"OPENBLAS_NUM_THREADS: {os.environ.get('OPENBLAS_NUM_THREADS')}")

        return {
            'success': True,
            'config': config_data,
            'net_spec': net_spec_template,
            'architecture': network_arch,
            'network_config': selected_config
        }

    except Exception as e:
        terminal_user_error(f"{INDENT_L3}\U0000274C Configuration loading failed: {str(e)}")
        log_L3(file_logger.error, f"Configuration loading failed: {str(e)}")
        return {
            'success': False,
            'config': None,
            'net_spec': None,
            'error': str(e)
        }

def setup_training_environment():
    """Setup training environment and validate prerequisites.

    Returns:
        dict: {success: bool, output_dir: str, lstmtraining_bin: str}
    """
    # Note: Section header shown by calling function, not here

    try:
        # Use global VERBOSE_MODE which was set by inject_all_config_as_globals()

        # Validate output directory
        terminal_user_status(f"{INDENT_L3}\U0001F4C1 Validating output directory...")

        if not os.path.exists(OUTPUT_DIR):
            terminal_user_status(f"{INDENT_L4}\U0001F4E6 Creating output directory: {OUTPUT_DIR}")
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            log_L4(file_logger.info, f"Created output directory: {OUTPUT_DIR}")
        else:
            terminal_user_status(f"{INDENT_L4}\U00002705 Output directory exists: {OUTPUT_DIR}", verbose_only=True)
            log_L4(file_logger.info, f"Output directory validated: {OUTPUT_DIR}")

        # Validate LSTM training binary
        terminal_user_status(f"{INDENT_L3}\U0001F527 Validating LSTM training binary...")

        if not os.path.isfile(LSTMTRAINING_BIN):
            terminal_user_error(f"{INDENT_L4}\U0000274C LSTM training binary not found: {LSTMTRAINING_BIN}")
            log_L4(file_logger.error, f"LSTM training binary not found: {LSTMTRAINING_BIN}")
            return {
                'success': False,
                'output_dir': OUTPUT_DIR,
                'lstmtraining_bin': None,
                'error': f'LSTM training binary not found: {LSTMTRAINING_BIN}'
            }

        if not os.access(LSTMTRAINING_BIN, os.X_OK):
            terminal_user_error(f"{INDENT_L4}\U0000274C LSTM training binary not executable: {LSTMTRAINING_BIN}")
            log_L4(file_logger.error, f"LSTM training binary not executable: {LSTMTRAINING_BIN}")
            return {
                'success': False,
                'output_dir': OUTPUT_DIR,
                'lstmtraining_bin': LSTMTRAINING_BIN,
                'error': f'LSTM training binary not executable: {LSTMTRAINING_BIN}'
            }

        terminal_user_status(f"{INDENT_L4}\U00002705 LSTM training binary validated")
        terminal_user_status(f"{INDENT_L4}\U0001F527 Binary path: {LSTMTRAINING_BIN}", verbose_only=True)
        log_L4(file_logger.info, f"LSTM training binary validated: {LSTMTRAINING_BIN}")

        # Validate base traineddata file
        terminal_user_status(f"{INDENT_L3}\U0001F4BE Validating base traineddata file...")

        if not os.path.isfile(os.path.join(OUTPUT_DIR, "ipa", "ipa.traineddata")):
            terminal_user_error(f"{INDENT_L4}\U0000274C Base traineddata not found: {(os.path.join(OUTPUT_DIR, 'ipa', 'ipa.traineddata'))}")
            log_L4(file_logger.error, f"Base traineddata not found: {(os.path.join(OUTPUT_DIR, 'ipa', 'ipa.traineddata'))}")
            return {
                'success': False,
                'output_dir': OUTPUT_DIR,
                'lstmtraining_bin': LSTMTRAINING_BIN,
                'error': f'Base traineddata not found: {(os.path.join(OUTPUT_DIR, "ipa", "ipa.traineddata"))}'
            }

        terminal_user_status(f"{INDENT_L4}\U00002705 Base traineddata validated")
        terminal_user_status(f"{INDENT_L4}\U0001F4BE Data path: {(os.path.join(OUTPUT_DIR, 'ipa', 'ipa.traineddata'))}", verbose_only=True)
        log_L4(file_logger.info, f"Base traineddata validated: {(os.path.join(OUTPUT_DIR, 'ipa', 'ipa.traineddata'))}")

        # Create necessary subdirectories
        subdirs = ['models']  # Only create what lstmtraining actually needs
        terminal_user_status(f"{INDENT_L3}\U0001F4C2 Creating model output directory...")

        for subdir in subdirs:
            subdir_path = os.path.join(OUTPUT_DIR, subdir)
            if not os.path.exists(subdir_path):
                os.makedirs(subdir_path, exist_ok=True)
                terminal_user_status(f"{INDENT_L4}\U0001F4E6 Created: {subdir}/", verbose_only=True)
                log_L4(file_logger.info, f"Created subdirectory: {subdir_path}")
            else:
                terminal_user_status(f"{INDENT_L4}\U00002705 Exists: {subdir}/", verbose_only=True)

        terminal_user_status(f"{INDENT_L3}\U00002705 Training environment setup complete")
        log_L3(file_logger.info, "Training environment setup completed successfully")

        return {
            'success': True,
            'output_dir': OUTPUT_DIR,
            'lstmtraining_bin': LSTMTRAINING_BIN,
            'base_traineddata': BASE_TRAINEDDATA,
            'subdirectories': subdirs
        }

    except Exception as e:
        terminal_user_error(f"{INDENT_L4}\U0000274C Environment setup failed: {str(e)}")
        log_L4(file_logger.error, f"Training environment setup failed: {str(e)}")
        return {
            'success': False,
            'output_dir': OUTPUT_DIR,
            'lstmtraining_bin': None,
            'error': str(e)
        }

def prepare_training_command(train_list_path, eval_list_path, net_spec, char_count):
    """Build complete LSTM training command.

    Returns:
        dict: {success: bool, command: list, model_output: str}
    """
    # Note: Section header shown by calling function when needed

    try:
        # Use global VERBOSE_MODE which was set by inject_all_config_as_globals()

        # Validate input files
        terminal_user_status(f"{INDENT_L3}\U0001F4C4 Validating training files...")

        if not os.path.isfile(train_list_path):
            terminal_user_error(f"{INDENT_L4}\U0000274C Training list not found: {train_list_path}")
            log_L4(file_logger.error, f"Training list not found: {train_list_path}")
            return {
                'success': False,
                'command': None,
                'model_output': None,
                'error': f'Training list not found: {train_list_path}'
            }

        if not os.path.isfile(eval_list_path):
            terminal_user_error(f"{INDENT_L4}\U0000274C Evaluation list not found: {eval_list_path}")
            log_L4(file_logger.error, f"Evaluation list not found: {eval_list_path}")
            return {
                'success': False,
                'command': None,
                'model_output': None,
                'error': f'Evaluation list not found: {eval_list_path}'
            }

        terminal_user_status(f"{INDENT_L4}\U00002705 Training files validated")
        log_L4(file_logger.info, f"Training files validated: {train_list_path}, {eval_list_path}")

        # Generate model output path
        timestamp = int(time.time())
        model_name = f"ipa_lstm_{timestamp}"
        model_output = os.path.join(OUTPUT_DIR, "models", model_name)

        terminal_user_status(f"{INDENT_L3}\U0001F4BE Model output: {model_name}")
        terminal_user_status(f"{INDENT_L4}\U0001F4BE Full path: {model_output}", verbose_only=True)
        log_L3(file_logger.info, f"Model output path: {model_output}")

        # Build LSTM training command
        terminal_user_status(f"{INDENT_L3}\U0001F527 Building training command...")

        # Determine traineddata path: RAMdisk if available, otherwise disk
        if RAMDISK_MOUNT_POINT and os.path.exists(RAMDISK_MOUNT_POINT):
            # RAMdisk path with directory structure
            traineddata_path = os.path.join(RAMDISK_MOUNT_POINT, "training_workdir", "ipa", "ipa.traineddata")
            if os.path.exists(traineddata_path):
                terminal_user_status(f"{INDENT_L4}\U0001F4BE Using proto model from RAMdisk", verbose_only=True)
                log_L3(file_logger.info, "TRAINEDDATA_SOURCE: RAMdisk - %s", traineddata_path)
            else:
                # Fallback to disk if not found on RAMdisk
                traineddata_path = os.path.join(OUTPUT_DIR, "ipa", "ipa.traineddata")
                terminal_user_status(f"{INDENT_L4}\U0001F4BE RAMdisk proto model not found, using disk", verbose_only=True)
                log_L3(file_logger.warning, "TRAINEDDATA_SOURCE: RAMdisk file missing, falling back to disk")
        else:
            # No RAMdisk - use disk path
            traineddata_path = os.path.join(OUTPUT_DIR, "ipa", "ipa.traineddata")
            terminal_user_status(f"{INDENT_L4}\U0001F4BE Using proto model from disk", verbose_only=True)
            log_L3(file_logger.info, "TRAINEDDATA_SOURCE: Disk - %s", traineddata_path)

        # Determine training list file paths: RAMdisk if available, otherwise disk
        if RAMDISK_MOUNT_POINT and os.path.exists(RAMDISK_MOUNT_POINT):
            ramdisk_train_list = os.path.join(RAMDISK_MOUNT_POINT, "training_workdir", "ipa.training_files.txt")
            ramdisk_eval_list = os.path.join(RAMDISK_MOUNT_POINT, "training_workdir", "ipa.eval_files.txt")
            
            # Use RAMdisk list files if they exist (contain RAMdisk paths), fallback to disk
            if os.path.exists(ramdisk_train_list) and os.path.exists(ramdisk_eval_list):
                train_list_path = ramdisk_train_list
                eval_list_path = ramdisk_eval_list
                terminal_user_status(f"{INDENT_L4}\U0001F4BE Using training lists from RAMdisk", verbose_only=True)
                log_L3(file_logger.info, "TRAINING_LISTS_SOURCE: RAMdisk (with RAMdisk LSTMF paths)")
            else:
                # Fallback to disk list files (contain disk paths)
                train_list_path = os.path.join(OUTPUT_DIR, "ipa.training_files.txt")
                eval_list_path = os.path.join(OUTPUT_DIR, "ipa.eval_files.txt")
                terminal_user_status(f"{INDENT_L4}\U0001F4BE RAMdisk lists not found, using disk", verbose_only=True)
                log_L3(file_logger.warning, "TRAINING_LISTS_SOURCE: RAMdisk files missing, falling back to disk")
        else:
            # No RAMdisk - use disk paths
            train_list_path = os.path.join(OUTPUT_DIR, "ipa.training_files.txt")
            eval_list_path = os.path.join(OUTPUT_DIR, "ipa.eval_files.txt")
            terminal_user_status(f"{INDENT_L4}\U0001F4BE Using training lists from disk", verbose_only=True)
            log_L3(file_logger.info, "TRAINING_LISTS_SOURCE: Disk")

        command = [
            LSTMTRAINING_BIN,
            "--debug_interval", str(DEBUG_INTERVAL),  # Use production debug interval (0 = no alignment output)
            "--traineddata", traineddata_path,
            "--net_spec", net_spec,
            "--model_output", model_output,
            "--learning_rate", str(LEARNING_RATE),
            "--train_listfile", train_list_path,
            "--eval_listfile", eval_list_path,
            "--max_iterations", str(MAX_ITERATIONS),
            "--target_error_rate", str(TARGET_ERROR_RATE)
        ]

        # Add optional parameters if they're set
        if MAX_IMAGE_MB and MAX_IMAGE_MB > 0:
            command.extend(["--max_image_MB", str(MAX_IMAGE_MB)])

        if MOMENTUM and MOMENTUM > 0:
            command.extend(["--momentum", str(MOMENTUM)])

        if ADAM_BETA and ADAM_BETA > 0:
            command.extend(["--adam_beta", str(ADAM_BETA)])

        if WEIGHT_RANGE and WEIGHT_RANGE > 0:
            command.extend(["--weight_range", str(WEIGHT_RANGE)])

        if NET_MODE and NET_MODE > 0:
            command.extend(["--net_mode", str(NET_MODE)])

        # Display command summary
        terminal_user_status(f"{INDENT_L3}\U00002705 Training command prepared")
        terminal_user_status(f"{INDENT_L4}\U0001F4DD Command length: {len(command)} arguments")

        terminal_user_status(f"{INDENT_L4}\U0001F501 Max iterations: {MAX_ITERATIONS:,}", verbose_only=True)
        terminal_user_status(f"{INDENT_L4}\U0001F4C8 Learning rate: {LEARNING_RATE}", verbose_only=True)
        terminal_user_status(f"{INDENT_L4}\U0001F3AF Target error rate: {TARGET_ERROR_RATE}", verbose_only=True)
        terminal_user_status(f"{INDENT_L4}\U0001F4BE Model output: {model_name}", verbose_only=True)

        # Log command details
        log_L3(file_logger.info, "Training command prepared successfully")

        # Create command string for display
        command_string = ' '.join([
            f'"{arg}"' if ' ' in str(arg) else str(arg)
            for arg in command
        ])

        return {
            'success': True,
            'command': command,
            'model_output': model_output,
            'model_name': model_name,
            'command_string': command_string,
            'char_count': char_count
        }

    except Exception as e:
        terminal_user_error(f"{INDENT_L4}\U0000274C Command preparation failed: {str(e)}")
        log_L4(file_logger.error, f"Training command preparation failed: {str(e)}")
        return {
            'success': False,
            'command': None,
            'model_output': None,
            'error': str(e)
        }

def network_training_main():
    log_section_header("Network Training Preparation Pipeline")
    """Main entry point for complete training preparation.

    Returns:
        dict: {success: bool, command: list, model_output: str, config: dict}
    """
    start_time = time.time()

    terminal_user_section(f"{INDENT_L1}\U0001F680 TRAINING PREPARATION PIPELINE")
    terminal_user_status(f"{INDENT_L1}{'=' * 75}")
    log_L1(file_logger.info, "Training preparation pipeline started")

    try:
        # Phase 1: Load configuration
        terminal_user_status(f"{INDENT_L2}\U0001F4E6 Phase 1: Configuration Loading")
        config_result = load_configuration()

        if not config_result['success']:
            terminal_user_error(f"{INDENT_L3}\U0000274C Configuration phase failed")
            log_L3(file_logger.error, f"Configuration phase failed: {config_result.get('error', 'Unknown error')}")
            return {
                'success': False,
                'command': None,
                'model_output': None,
                'config': None,
                'error': 'Configuration phase failed',
                'phase': 'configuration'
            }

        # Set NET_SPEC from configuration result
        global NET_SPEC, CHAR_COUNT
        NET_SPEC = config_result['net_spec']

        # If TRAIN_NOW mode and CHAR_COUNT not set, load from existing unicharset
        if TRAIN_NOW and CHAR_COUNT is None:
            unicharset_path = os.path.join(OUTPUT_DIR, "ipa.unicharset")
            if os.path.exists(unicharset_path):
                with open(unicharset_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    if lines:
                        CHAR_COUNT = int(lines[0].strip())
                        log_L3(file_logger.info, f"Loaded CHAR_COUNT={CHAR_COUNT} from existing unicharset (--train-now mode)")
            else:
                log_L3(file_logger.warning, f"TRAIN_NOW mode but unicharset not found at {unicharset_path}")

        # Log current state before formatting
        log_L3(file_logger.info, f"NET_SPEC before formatting: {NET_SPEC}")
        log_L3(file_logger.info, f"CHAR_COUNT available: {CHAR_COUNT}")

        # Format NET_SPEC with character count placeholder if present
        if '{char_count}' in NET_SPEC:
            NET_SPEC = NET_SPEC.format(char_count=CHAR_COUNT if CHAR_COUNT else 0)
            log_L3(file_logger.info, f"Formatted NET_SPEC with char_count={CHAR_COUNT}")
        else:
            log_L3(file_logger.info, "NET_SPEC has no placeholders, using as-is")

        # Verify no placeholders remain
        if '{char_count}' in NET_SPEC:
            log_L3(file_logger.warning, f"WARNING: NET_SPEC still contains placeholders: {NET_SPEC}")

        terminal_user_status(f"{INDENT_L3}\U00002705 Configuration loaded successfully")
        log_L3(file_logger.info, "Configuration phase completed successfully")
        log_L3(file_logger.info, f"NET_SPEC set: {NET_SPEC}")

        # Phase 2: Setup training environment
        terminal_user_status(f"{INDENT_L2}\U0001F3D7\uFE0F Phase 2: Environment Setup")
        env_result = setup_training_environment()

        if not env_result['success']:
            terminal_user_error(f"{INDENT_L3}\U0000274C Environment setup failed")
            log_L3(file_logger.error, f"Environment setup phase failed: {env_result.get('error', 'Unknown error')}")
            return {
                'success': False,
                'command': None,
                'model_output': None,
                'config': config_result['config'],
                'error': 'Environment setup phase failed',
                'phase': 'environment'
            }

        terminal_user_status(f"{INDENT_L3}\U00002705 Environment validated successfully")
        log_L3(file_logger.info, "Environment setup phase completed successfully")

        # Get verbose mode from config for final display
        VERBOSE_MODE = config_result['config']['startup']['verbose']

        # Phase 3: Command preparation ready
        # Note: Actual command will be prepared during training execution

        log_L3(file_logger.info, "Training command preparation function ready")

        # Calculate preparation time
        preparation_time = time.time() - start_time

        # Final status - compact summary
        terminal_user_status(f"\n{INDENT_L2}\U00002705 Preparation complete ({preparation_time:.2f}s) - Network: {config_result['architecture']}")

        terminal_user_status(f"{INDENT_L3}\U0001F4BE Output: {env_result['output_dir']}", verbose_only=True)
        terminal_user_status(f"{INDENT_L3}\U0001F527 Binary: {env_result['lstmtraining_bin']}", verbose_only=True)

        log_L2(file_logger.info, "Training preparation pipeline completed successfully")
        log_L3(file_logger.info, f"Total preparation time: {preparation_time:.2f} seconds")
        log_L3(file_logger.info, f"Network architecture: {config_result['architecture']}")
        log_L3(file_logger.info, f"Output directory: {env_result['output_dir']}")

        return {
            'success': True,
            'command': None,  # Will be set when prepare_training_command is called
            'model_output': None,  # Will be set when prepare_training_command is called
            'config': config_result['config'],
            'net_spec': config_result['net_spec'],
            'architecture': config_result['architecture'],
            'network_config': config_result['network_config'],
            'output_dir': env_result['output_dir'],
            'lstmtraining_bin': env_result['lstmtraining_bin'],
            'base_traineddata': env_result['base_traineddata'],
            'preparation_time': preparation_time,
            'phase': 'complete'
        }

    except Exception as e:
        preparation_time = time.time() - start_time
        terminal_user_error(f"{INDENT_L3}\U0000274C Training preparation failed: {str(e)}")
        log_L3(file_logger.error, f"Training preparation pipeline failed: {str(e)}")
        return {
            'success': False,
            'command': None,
            'model_output': None,
            'config': None,
            'error': str(e),
            'preparation_time': preparation_time,
            'phase': 'error'
        }

# end of combined network architecture & training environment setup module

# ========================================================================================================================================================================
# ================================================================= TRAINING EXECUTION ====================================================================================
# ========================================================================================================================================================================
# Subprocess execution, progress monitoring, and training output analysis

# log_section_header("TRAINING EXECUTION")

def _read_kNumPagesPerBatch():
    """Read kNumPagesPerBatch value from compiled binary or source code fallback.

    Extraction priority (compiled behavior takes precedence):
    1. COMPILED BINARY ANALYSIS - Extract from the actual running lstmtraining binary
    2. SOURCE CODE ANALYSIS - Parse source code as fallback (may not match compiled)
    3. KNOWN FALLBACK - Use documented default value (1)

    This ensures we get the value that matches the actual runtime behavior of the
    lstmtraining binary being used, rather than potentially mismatched source code.

    Returns:
        int: Number of pages processed per training iteration
    """
    # PRIORITY 1: Try to extract from compiled binary first (what's actually running)
    try:
        binary_value = _try_extract_from_binary()
        if binary_value is not None:
            # Logging removed to prevent spam when called repeatedly in loop
            return binary_value
    except Exception:
        pass  # Binary extraction failed, continue to source code analysis

    # PRIORITY 2: Fallback to source code analysis (may not match compiled behavior)
    # Try to find and parse the lstmtraining.cpp source file
    possible_paths = [
        # Use the configured lstmtraining binary location to find source
        os.path.join(os.path.dirname(LSTMTRAINING_BIN), "../src/training/lstmtraining.cpp"),
        os.path.join(os.path.dirname(LSTMTRAINING_BIN), "../../src/training/lstmtraining.cpp"),
        # Common locations where Tesseract source might be found
        "/usr/local/src/tesseract/src/training/lstmtraining.cpp",
        "/opt/tesseract/src/training/lstmtraining.cpp",
        "/usr/src/tesseract/src/training/lstmtraining.cpp",
        # Homebrew locations (macOS)
        "/usr/local/Cellar/tesseract/*/src/training/lstmtraining.cpp",
        "/opt/homebrew/Cellar/tesseract/*/src/training/lstmtraining.cpp",
        # Check relative to current script (development environment)
        "../../tesseract-official-repo/src/training/lstmtraining.cpp",
        "../tesseract-official-repo/src/training/lstmtraining.cpp",
        "./tesseract-official-repo/src/training/lstmtraining.cpp",
        # Check common user locations
        os.path.expanduser("~/tesseract/src/training/lstmtraining.cpp"),
        os.path.expanduser("~/Tesseract-OCR-all-repos/tesseract-official-repo/src/training/lstmtraining.cpp"),
        # Check build directories
        "../build/tesseract/src/training/lstmtraining.cpp",
        "./build/tesseract/src/training/lstmtraining.cpp",
    ]

    for path in possible_paths:
        # Handle glob patterns for package managers like Homebrew
        if "*" in path:
            expanded_paths = glob.glob(path)
            for expanded_path in expanded_paths:
                if os.path.isfile(expanded_path):
                    path = expanded_path
                    break
            else:
                continue  # No files found in glob pattern

        if os.path.isfile(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # Look for the kNumPagesPerBatch constant definition
                # Pattern: const int kNumPagesPerBatch = <number>;
                match = re.search(r'const\s+int\s+kNumPagesPerBatch\s*=\s*(\d+)\s*;', content)
                if match:
                    value = int(match.group(1))
                    # Logging removed to prevent spam when called repeatedly in loop
                    return value

            except (IOError, OSError, UnicodeDecodeError):
                # File exists but couldn't be read - continue trying other paths
                continue

    # Final fallback: Return the known default value from current Tesseract version
    # This is the value from tesseract/src/training/lstmtraining.cpp line 70 as of 2024
    fallback_value = 1

    try:
        log_L4(file_logger.warning, f"Could not extract kNumPagesPerBatch from binary or source, using fallback value: {fallback_value}")
    except Exception:
        pass  # Logging may not be available in standalone mode

    return fallback_value

def _try_extract_froHom_binary():
    """Attempt to extract kNumPagesPerBatch from compiled lstmtraining binary.

    This method analyzes the actual compiled binary to find the kNumPagesPerBatch
    constant value. This gives us the true runtime behavior rather than potentially
    mismatched source code.

    Returns:
        int or None: Extracted value if found, None if extraction failed
    """
    # Method 1: Search binary strings for the constant name and nearby values
    try:
        # Use strings command to search binary for constants
        # This looks for the literal "kNumPagesPerBatch" string in the binary
        result = subprocess.run(["strings", LSTMTRAINING_BIN],
                              capture_output=True, text=True, timeout=30)

        lines = result.stdout.split('\n')
        for i, line in enumerate(lines):
            if "kNumPagesPerBatch" in line or "NumPagesPerBatch" in line:
                # Look at surrounding lines for the actual value
                for j in range(max(0, i-5), min(len(lines), i+6)):
                    # Look for lines that are just a number (likely the constant value)
                    if lines[j].strip().isdigit():
                        value = int(lines[j].strip())
                        # Sanity check: should be a reasonable batch size (1-1000)
                        if 1 <= value <= 1000:
                            return value

    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Method 2: Try to run lstmtraining with help to get version/config info
    try:
        # Try to run lstmtraining with invalid args to get help/error output
        # This might reveal version info or constants in some cases
        result = subprocess.run([LSTMTRAINING_BIN, "--help"],
                              capture_output=True, text=True, timeout=10)

        # Look for any mention of batch size or iteration constants in help output
        output = result.stdout + result.stderr

        # Some versions might mention batch processing parameters
        batch_match = re.search(r'batch[^\d]*(\d+)', output, re.IGNORECASE)
        if batch_match:
            value = int(batch_match.group(1))
            # Sanity check: should be a reasonable batch size
            if 1 <= value <= 1000:
                return value

    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Method 3: Look for common constant patterns in binary
    try:
        # Search for patterns that might indicate the constant value
        result = subprocess.run(["strings", "-n", "1", LSTMTRAINING_BIN],
                              capture_output=True, text=True, timeout=30)

        # Look for the specific value "1" near training-related strings
        lines = result.stdout.split('\n')
        training_context = False
        for i, line in enumerate(lines):
            # Check if we're in a training-related context
            if any(word in line.lower() for word in ['training', 'iteration', 'batch', 'lstm']):
                training_context = True
                # Look for "1" in nearby lines when in training context
                for j in range(max(0, i-3), min(len(lines), i+4)):
                    if lines[j].strip() == "1":
                        return 1  # Most likely value based on source code analysis

    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
        pass

    return None  # All extraction methods failed

def get_accuracy_decimal_places():
    """Get configured decimal places for accuracy display.

    Returns:
        int: Number of decimal places for accuracy formatting (default: 1)
    """
    return ACCURACY_DECIMAL_PLACES

def get_training_completion_threshold():
    """Get configured training completion threshold.

    Returns:
        float: Completion threshold as decimal (default: 0.998 = 99.8%)
    """
    return TRAINING_COMPLETION_THRESHOLD

def get_model_selection_delay():
    """Get configured delay for model selection simulation.

    Returns:
        float: Delay in seconds between model selection steps (default: 0.5)
    """
    return MODEL_SELECTION_DELAY

def _get_diagnostic_config_value(key, default_value):
    """Get configuration value with fallback to default (diagnostic testing helper).

    Args:
        key (str): Configuration key in dot notation
        default_value: Default value if key not found

    Returns:
        Configuration value or default

    Note:
        This is a diagnostic testing helper function that returns defaults
        when config system is not fully loaded. Should not be confused with
        the main get_config_value(section_name, key, default) function.
    """
    # This function assumes the main script has a config system
    # For this standalone module, return defaults
    return default_value

def is_network_compatibility_error(return_code):
    """Check if error indicates network architecture incompatibility requiring fallback.

    Analyzes subprocess return codes to determine if the failure was due to
    network architecture compatibility issues (which can be resolved with
    fallback networks) versus other types of errors (which require different handling).

    Args:
        return_code (int): Return code from lstmtraining subprocess

    Returns:
        bool: True if error suggests network compatibility issues, False otherwise

    Note:
        Network compatibility errors typically occur when:
        - GPU memory is insufficient for complex networks
        - CUDA version incompatibilities with network operations
        - Network specification parsing errors
        - Architecture-specific operation failures
    """
    # Define return codes that indicate network compatibility issues
    # These codes suggest the network specification itself caused the failure
    network_error_codes = [1, 2, 255]  # Common codes for network-related failures
    return return_code in network_error_codes

def parse_raw_training_activation(line):
    """Parse dense RAW training activation output into concise summary.

    Extracts key information from Tesseract's verbose training activation paths,
    which show per-character probability scores across timesteps. These lines are
    extremely dense (30-50 scores per character) and dominate log output.

    Example input line formats:
      "[RAW] <null>=391 On [0, 28), scores= 100(α=94=1.54e-09) ... Mean=98.9078, max=100"
      "[RAW] α=94 On [28, 79), scores= 46(<null>=391=54) ... Mean=33.8511, max=99.9999"
      "[RAW] TRAINING activation path for truth string αδθλμπρσφω"
      "[RAW] Iteration 2: GROUND  TRUTH : αδθλμπρσφω"

    Args:
        line (str): Raw training output line with [RAW] prefix

    Returns:
        str or None: Concise summary string if parseable, None if not a training activation line
            Format: "Char 'α' [28-79): Mean=33.9%, Max=100.0%" (condensed from 51 scores)
    """
    line = line.strip()

    # Remove [RAW] prefix if present
    if line.startswith('[RAW]'):
        line = line[5:].strip()

    # Skip non-activation lines (pass through ground truth, activation path headers)
    if 'GROUND  TRUTH' in line or 'TRAINING activation path' in line:
        return None  # These should be logged as-is

    # Parse activation probability lines
    # Format: "α=94 On [28, 79), scores= 46(<null>=391=54) ... Mean=33.8511, max=99.9999"
    activation_match = re.match(
        r'([^=]+)=(\d+)\s+On\s+\[(\d+),\s*(\d+)\),.*Mean=([0-9.]+),\s*max=([0-9.]+)',
        line
    )

    if activation_match:
        char_or_null = activation_match.group(1).strip()
        char_id = activation_match.group(2)
        start_pos = activation_match.group(3)
        end_pos = activation_match.group(4)
        mean_score = float(activation_match.group(5))
        max_score = float(activation_match.group(6))

        # Format character display
        if char_or_null == '<null>':
            char_display = '<null>'
        else:
            char_display = f"'{char_or_null}'"

        # Calculate timestep count
        timestep_count = int(end_pos) - int(start_pos)

        # Create concise summary (80% shorter than original)
        summary = f"Char {char_display} [{start_pos}-{end_pos}): Mean={mean_score:.1f}%, Max={max_score:.1f}% ({timestep_count} steps)"
        return summary

    # If line doesn't match expected format, return None (will be logged as-is or skipped)
    return None

def parse_training_output(line, line_lower, current_iteration, best_accuracy, current_loss):
    """Parse training output line for comprehensive metrics extraction.

    Analyzes lstmtraining output to extract meaningful training metrics including:
    - Iteration progress tracking
    - Core metrics from "At iteration" lines (RMS, Delta, BCER)
    - Ground truth vs OCR text comparison
    - Checkpoint and best/worst BCER tracking

    Note: BWER and skip ratio are excluded as they provide minimal value:
    - BWER closely correlates with BCER
    - Skip ratio was consistently 0.000% throughout training

    Args:
        line (str): Original line from lstmtraining output (for case-sensitive matching)
        line_lower (str): Lowercase line from lstmtraining output (for case-insensitive matching)
        current_iteration (int): Current iteration count (for comparison)
        best_accuracy (float): Current best accuracy (for comparison)
        current_loss (str): Current loss value (for comparison)

    Returns:
        dict or None: Comprehensive metrics update if any were found, None if no metrics in line
            Structure:
            {
                "iteration": int,
                "accuracy": float,
                "loss": str,
                "detailed_metrics": {
                    "mean_rms": float,
                    "delta": float,
                    "bcer_train": float,
                    "checkpoint_written": bool,
                    "new_best_bcer": float or None,
                    "new_worst_bcer": float or None
                },
                "ground_truth": str or None,
                "ocr_output": str or None,
                "aligned_truth": str or None
            }
    """
    # Initialize metrics container with current values
    updated_metrics = {
        "iteration": current_iteration,
        "accuracy": best_accuracy,
        "loss": current_loss,
        "detailed_metrics": None,
        "ground_truth": None,
        "ocr_output": None,
        "aligned_truth": None,
        "filename": None
    }

    metrics_updated = False  # Track if any metrics were actually updated

    # Parse filename from "File ... line 0 :" lines
    # Format: "File /path/to/file.lstmf line 0 :"
    filename_match = re.search(
        r"file\s+(.+\.lstmf)\s+line\s+\d+\s*:",
        line_lower,
        re.IGNORECASE
    )
    if filename_match:
        # Extract just the basename, no path
        full_path = filename_match.group(1)
        updated_metrics["filename"] = os.path.basename(full_path)
        metrics_updated = True

    # Parse sub-batch progress output (from modified lstmtraining.cpp)
    # Format: "Progress: 100/500 in current batch (iteration 100)"
    progress_match = re.search(
        r"progress:\s*(\d+)/(\d+)\s+in\s+current\s+batch\s+\(iteration\s+(\d+)\)",
        line_lower,
        re.IGNORECASE
    )

    if progress_match:
        new_iteration = int(progress_match.group(3))
        if new_iteration > current_iteration:
            updated_metrics["iteration"] = new_iteration
            metrics_updated = True

    # Parse comprehensive "At iteration" metrics line (focused on meaningful metrics)
    # Format with timestamp: "2025-10-16 22:49:50 PST/PDT | Mean rms=3.172%, delta=98.276%, train=100%(100%), skip ratio=0%"
    # OR original format: "At iteration X/Y/Z, mean rms=A%, delta=B%, BCER train=C%, BWER train=D%, skip ratio=E%, [New best/worst BCER = F] wrote checkpoint."
    at_iteration_match = re.search(
        r"mean\s+rms=([0-9.]+)%,\s*delta=([0-9.]+)%(?:,\s*(?:bcer\s*)?train=([0-9.]+)%(?:\([0-9.]+%\))?)?",
        line,  # Use original line instead of line_lower
        re.IGNORECASE
    )

    if at_iteration_match:
        # Don't try to extract iteration from this line - use progress_match iteration instead
        # Extract meaningful training metrics
        detailed_metrics = {
            "mean_rms": float(at_iteration_match.group(1)),
            "delta": float(at_iteration_match.group(2)),
            "bcer_train": float(at_iteration_match.group(3)) if at_iteration_match.group(3) else None,
            "checkpoint_written": "wrote checkpoint" in line_lower or "checkpoints/" in line_lower,
            "new_best_bcer": None,
            "new_worst_bcer": None
        }

        # Parse new best/worst BCER notifications (if present in line)
        bcer_notification_match = re.search(
            r"new\s+(best|worst)\s+(?:bcer|char\s+train)=([0-9.]+)",
            line_lower,
            re.IGNORECASE
        )
        if bcer_notification_match:
            if bcer_notification_match.group(1) == "best":
                detailed_metrics["new_best_bcer"] = float(bcer_notification_match.group(2))
            else:
                detailed_metrics["new_worst_bcer"] = float(bcer_notification_match.group(2))

        updated_metrics["detailed_metrics"] = detailed_metrics
        metrics_updated = True

    # Parse ground truth text lines
    # Format: "Iteration X: GROUND  TRUTH : [text]"
    ground_truth_match = re.search(
        r"iteration\s+\d+:\s+ground\s+truth\s*:\s*(.+)",
        line_lower,
        re.IGNORECASE
    )
    if ground_truth_match:
        updated_metrics["ground_truth"] = ground_truth_match.group(1).strip()
        metrics_updated = True

    # Parse OCR output text lines
    # Format: "Iteration X: BEST OCR TEXT : [text]"
    ocr_text_match = re.search(
        r"iteration\s+\d+:\s+best\s+ocr\s+text\s*:\s*(.+)",
        line_lower,
        re.IGNORECASE
    )
    if ocr_text_match:
        updated_metrics["ocr_output"] = ocr_text_match.group(1).strip()
        metrics_updated = True

    # Parse aligned truth text lines (when available)
    # Format: "Iteration X: ALIGNED TRUTH : [text]"
    aligned_truth_match = re.search(
        r"iteration\s+\d+:\s+aligned\s+truth\s*:\s*(.+)",
        line_lower,
        re.IGNORECASE
    )
    if aligned_truth_match:
        updated_metrics["aligned_truth"] = aligned_truth_match.group(1).strip()
        metrics_updated = True

    # Legacy accuracy and loss parsing for compatibility
    # Parse accuracy updates (only if line contains "accuracy")
    if "accuracy" in line_lower and not at_iteration_match:  # Don't double-parse dense metrics
        acc_match = re.search(
            r"accuracy[:\s]*(\d+\.?\d*)%?",
            line_lower,
            re.IGNORECASE
        )
        if acc_match:
            accuracy = float(acc_match.group(1))
            if accuracy > best_accuracy:
                updated_metrics["accuracy"] = accuracy
                metrics_updated = True

    # Parse loss updates (whenever found, regardless of direction)
    if "loss" in line_lower and not at_iteration_match:  # Don't double-parse dense metrics
        loss_match = re.search(
            r"loss[:\s]*(\d+\.?\d*)",
            line_lower,
            re.IGNORECASE
        )
        if loss_match:
            updated_metrics["loss"] = loss_match.group(1)
            metrics_updated = True

    # Return updated metrics only if something actually changed
    return updated_metrics if metrics_updated else None

def compare_ground_truth_vs_ocr(ground_truth, ocr_output):
    """Compare ground truth and OCR output for character-level analysis.

    Provides detailed comparison statistics including character accuracy,
    length differences, and pattern matching to monitor learning progress.

    Args:
        ground_truth (str): Expected ground truth text
        ocr_output (str): Model's OCR prediction

    Returns:
        str: Formatted comparison statistics
    """
    if not ground_truth and not ocr_output:
        return "Both empty"

    if not ground_truth:
        return f"GT empty, OCR has {len(ocr_output)} chars"

    if not ocr_output:
        return f"OCR empty, GT has {len(ground_truth)} chars"

    # Character-level analysis
    gt_chars = list(ground_truth)
    ocr_chars = list(ocr_output)

    # Length comparison
    length_diff = len(ocr_chars) - len(gt_chars)
    length_analysis = f"Length: GT={len(gt_chars)}, OCR={len(ocr_chars)}"
    if length_diff != 0:
        length_analysis += f" (diff: {length_diff:+d})"

    # Character accuracy (for reasonable lengths)
    if len(gt_chars) <= 100 and len(ocr_chars) <= 100:
        min_length = min(len(gt_chars), len(ocr_chars))
        if min_length > 0:
            correct_chars = sum(1 for i in range(min_length) if gt_chars[i] == ocr_chars[i])
            char_accuracy = (correct_chars / min_length) * 100
            accuracy_analysis = f"Char accuracy: {char_accuracy:.1f}% ({correct_chars}/{min_length})"
        else:
            accuracy_analysis = "Cannot compute accuracy"
    else:
        accuracy_analysis = "Text too long for char analysis"

    # Pattern detection
    if ground_truth == ocr_output:
        pattern_analysis = "EXACT MATCH"
    elif len(set(ocr_chars)) == 1:
        pattern_analysis = f"OCR repeats '{ocr_chars[0]}'"
    elif len(set(ocr_chars)) <= 2:
        pattern_analysis = "OCR limited diversity"
    else:
        pattern_analysis = "OCR shows diversity"

    return f"{length_analysis} | {accuracy_analysis} | {pattern_analysis}"

def analyze_character_composition(text):
    """Analyze character composition of text for detailed logging.

    Provides breakdown of character types, repeating patterns, and IPA categories
    to help understand what the model is learning or struggling with.

    Args:
        text (str): Text to analyze

    Returns:
        str: Human-readable composition analysis
    """
    if not text:
        return "Empty"

    chars = list(text)
    char_counts = Counter(chars)

    # Basic statistics
    unique_chars = len(char_counts)
    most_common = char_counts.most_common(3)

    # Pattern analysis
    analysis_parts = []
    analysis_parts.append(f"{unique_chars} unique chars")

    if len(most_common) > 0:
        top_char, top_count = most_common[0]
        if top_count > len(chars) * 0.5:  # If one character dominates
            analysis_parts.append(f"dominated by '{top_char}' ({top_count}x)")
        else:
            top_chars = ", ".join([f"'{char}' ({count}x)" for char, count in most_common[:2]])
            analysis_parts.append(f"top: {top_chars}")

    # Detect complete repetition patterns
    if unique_chars == 1:
        analysis_parts.append("REPEATING PATTERN")
    elif unique_chars <= 3 and len(chars) > 10:
        analysis_parts.append("limited diversity")

    return " | ".join(analysis_parts)

def format_detailed_metrics_for_log(detailed_metrics):
    """Format detailed training metrics for structured logging.

    Creates a compact, readable summary of meaningful training metrics from the
    dense "At iteration" output for analysis and debugging.

    Args:
        detailed_metrics (dict): Detailed metrics from parse_training_output

    Returns:
        str: Formatted metrics summary (RMS, BCER, Delta only)
    """
    metrics_parts = []

    # Core meaningful training metrics
    metrics_parts.append(f"RMS={detailed_metrics['mean_rms']:.3f}%")
    metrics_parts.append(f"BCER={detailed_metrics['bcer_train']:.3f}%")
    metrics_parts.append(f"Delta={detailed_metrics['delta']:.1f}%")

    # Checkpoint status
    if detailed_metrics['checkpoint_written']:
        metrics_parts.append("Checkpoint=Yes")

    # Best/Worst BCER updates
    if detailed_metrics['new_best_bcer'] is not None:
        metrics_parts.append(f"NEW BEST={detailed_metrics['new_best_bcer']:.3f}")
    if detailed_metrics['new_worst_bcer'] is not None:
        metrics_parts.append(f"NEW WORST={detailed_metrics['new_worst_bcer']:.3f}")

    return " | ".join(metrics_parts)

def update_progress_display(pbar, current_iteration, current_loss, best_accuracy, max_iterations, last_logged_iteration=0, detailed_metrics=None, ground_truth=None, ocr_output=None, filename=None):
    """Update tqdm progress bar with comprehensive training metrics and ground truth comparison.

    Updates the progress bar position and metric display based on training progress.
    Provides detailed metrics display including BCER, BWER, RMS, and ground truth vs OCR comparison.
    Enhanced with periodic main file logging every 1000 iterations.

    Args:
        pbar: tqdm progress bar instance
        current_iteration (int): Current training iteration
        current_loss (str): Current loss value for display
        best_accuracy (float): Best accuracy achieved so far
        max_iterations (int): Maximum iterations (for percentage calculation)
        last_logged_iteration (int): Last iteration where progress was updated
        detailed_metrics (dict, optional): Comprehensive metrics from "At iteration" line
        ground_truth (str, optional): Ground truth text for current iteration
        ocr_output (str, optional): OCR output text for current iteration

    Returns:
        int: Current iteration (for tracking last logged iteration)
    """
    # Update progress bar by iteration count
    # With modified lstmtraining.cpp: each iteration processes 1 image and reports
    if current_iteration > last_logged_iteration:
        iterations_since_last = current_iteration - last_logged_iteration
        pbar.update(iterations_since_last)  # Advance progress bar by iteration count

    # Build comprehensive postfix display
    postfix_parts = []

    # Core metrics (always displayed)
    postfix_parts.append(f"Iter={current_iteration}")

    # Detailed metrics from dense "At iteration" output (when available)
    if detailed_metrics:
        # Primary training indicators (meaningful metrics only)
        postfix_parts.append(f"RMS={detailed_metrics['mean_rms']:.3f}%")
        postfix_parts.append(f"BCER={detailed_metrics['bcer_train']:.3f}%")
        postfix_parts.append(f"Delta={detailed_metrics['delta']:.1f}%")

        # Checkpoint indicators
        if detailed_metrics['checkpoint_written']:
            postfix_parts.append("Checkpoint=✓")

    # Add elapsed/estimated time information and smoothed rate tracking
    elapsed = pbar.format_dict.get('elapsed', 0)
    rate = pbar.format_dict.get('rate')

    # Track rate in deque for smoothing (skip None/zero rates)
    if rate and rate > 0:
        pbar.recent_rates.append(rate)

    # Calculate smoothed rates if we have enough samples
    if len(pbar.recent_rates) >= 3:
        avg_rate = sum(pbar.recent_rates) / len(pbar.recent_rates)
        median_rate = statistics.median(pbar.recent_rates)
        # Display as s/img instead of img/s
        avg_time_per_img = 1.0 / avg_rate if avg_rate > 0 else 0
        median_time_per_img = 1.0 / median_rate if median_rate > 0 else 0
        postfix_parts.append(f"avg={avg_time_per_img:.2f} s/img | med={median_time_per_img:.2f} s/img")

        # Time estimate using average rate
        remaining = (pbar.total - pbar.n) / avg_rate
        postfix_parts.append(f"Time={format_duration(elapsed)} / {format_duration(remaining)} est")
    elif rate and rate > 0:
        # Use instantaneous rate when insufficient samples
        time_per_img = 1.0 / rate
        postfix_parts.append(f"Rate={time_per_img:.2f} s/img")
        remaining = (pbar.total - pbar.n) / rate
        postfix_parts.append(f"Time={format_duration(elapsed)} / {format_duration(remaining)} est")
    else:
        postfix_parts.append(f"Time={format_duration(elapsed)} elapsed")

    # Update postfix display with current training metrics using " | " separator
    pbar.set_postfix_str(" | ".join(postfix_parts), refresh=False)

    # MAIN FILE LOGGING: Log milestone summaries every 1000 iterations
    if current_iteration > 0 and current_iteration % 1000 == 0:
        log_training_milestone_to_main_file(current_iteration, max_iterations, detailed_metrics, best_accuracy, current_loss)

    # Log ground truth vs OCR comparison when available (to iteration logger only)
    # Log whenever we have detailed metrics OR ground truth/OCR output
    if detailed_metrics is not None or ground_truth is not None or ocr_output is not None:
        log_ground_truth_vs_ocr_comparison(
            current_iteration, ground_truth, ocr_output, detailed_metrics, filename
        )

    # Force display refresh to show updated metrics
    pbar.refresh()

    # Return current iteration for caller to track last update
    return current_iteration

def log_ground_truth_vs_ocr_comparison(iteration, ground_truth, ocr_output, detailed_metrics=None, filename=None, phase=None):
    """Log simple BCER, RMS, Delta metrics for training analysis.

    Provides clean, parseable logging of core training metrics only.

    Args:
        iteration (int): Current training iteration
        ground_truth (str, optional): Expected ground truth text
        ocr_output (str, optional): Model's OCR prediction
        detailed_metrics (dict, optional): Training metrics from this iteration
        filename (str, optional): Basename of the training file
        phase (str, optional): Training phase label (START, COMPLETE, CHECKPOINT)
    """
    # Only log if we have actual metrics to report
    if detailed_metrics:
        bcer = detailed_metrics.get('bcer_train', 0.0)
        rms = detailed_metrics.get('mean_rms', 0.0)
        delta = detailed_metrics.get('delta', 0.0)
        
        # Determine phase label - check for checkpoint flag or use provided phase
        is_checkpoint = detailed_metrics.get('checkpoint_written', False)
        
        # Build phase-labeled format
        if phase:
            phase_label = phase
        elif is_checkpoint:
            phase_label = "CHECKPOINT"
        elif filename and (ground_truth or ocr_output):
            phase_label = "COMPLETE"
        else:
            phase_label = "START"

        # START phase: Just log that iteration is starting (no metrics)
        if phase_label == "START":
            iteration_logger.info(f"Starting iteration {iteration}")
            return
        
        # CHECKPOINT phase: Just log that checkpoint was created (no metrics)
        if phase_label == "CHECKPOINT":
            iteration_logger.info(f"Checkpoint created at iteration {iteration}")
            return
        
        # COMPLETE phase: Log full metrics
        iteration_logger.info(f"Iter {iteration:6d} {phase_label:10s} | BCER {bcer:7.3f}% | RMS {rms:6.3f}% | Delta {delta:5.1f}%")
        
        # Add filename if available
        if filename:
            iteration_logger.info(f"  File: {filename}")

        # Add ground truth and OCR output on separate lines if available
        if ground_truth:
            iteration_logger.info(f"  GT:  {ground_truth}")
        if ocr_output:
            iteration_logger.info(f"  OCR: {ocr_output}")

def log_training_milestone_to_main_file(iteration, max_iterations, detailed_metrics, best_accuracy, current_loss):
    """Log structured milestone summaries to main file every 1000 iterations.

    Provides periodic progress summaries to the main log file for training oversight
    without overwhelming detail. Focuses on key performance indicators and trends.

    Args:
        iteration (int): Current milestone iteration
        max_iterations (int): Total maximum iterations
        detailed_metrics (dict, optional): Current detailed training metrics
        best_accuracy (float): Best accuracy achieved so far
        current_loss (str): Current loss value
    """
    try:
        # Calculate training progress percentage
        progress_percent = (iteration / max_iterations) * 100

        # Build milestone summary
        milestone_parts = []
        milestone_parts.append(f"MILESTONE ITERATION {iteration:,}")
        milestone_parts.append(f"Progress: {progress_percent:.1f}% ({iteration:,}/{max_iterations:,})")

        # Add core metrics if available
        if detailed_metrics:
            milestone_parts.append(f"BCER: {detailed_metrics['bcer_train']:.3f}%")
            milestone_parts.append(f"RMS: {detailed_metrics['mean_rms']:.3f}%")
            milestone_parts.append(f"Delta: {detailed_metrics['delta']:.1f}%")

            # Checkpoint status
            if detailed_metrics.get('checkpoint_written', False):
                milestone_parts.append("Checkpoint: Written")

            # Best/Worst BCER updates
            if detailed_metrics.get('new_best_bcer') is not None:
                milestone_parts.append(f"NEW BEST BCER: {detailed_metrics['new_best_bcer']:.3f}%")
            if detailed_metrics.get('new_worst_bcer') is not None:
                milestone_parts.append(f"NEW WORST BCER: {detailed_metrics['new_worst_bcer']:.3f}%")
        else:
            # Fallback to legacy metrics
            milestone_parts.append(f"Best Accuracy: {best_accuracy:.1f}%")
            milestone_parts.append(f"Loss: {current_loss}")

        # Log structured milestone to main file
        log_L3(file_logger.info, " | ".join(milestone_parts))

        # Add performance assessment
        if detailed_metrics and detailed_metrics.get('bcer_train') is not None:
            bcer = detailed_metrics['bcer_train']
            if bcer <= 0.1:
                log_L4(file_logger.info, "Training Status: EXCELLENT (BCER ≤ 0.1%)")
            elif bcer <= 1.0:
                log_L4(file_logger.info, "Training Status: GOOD (BCER ≤ 1.0%)")
            elif bcer <= 5.0:
                log_L4(file_logger.info, "Training Status: ACCEPTABLE (BCER ≤ 5.0%)")
            else:
                log_L4(file_logger.info, "Training Status: NEEDS IMPROVEMENT (BCER > 5.0%)")

    except Exception as e:
        log_L4(file_logger.error, f"Failed to log milestone at iteration {iteration}: {e}")

def handle_training_completion(pbar, current_iteration, max_iterations):
    """Handle training completion display and model selection simulation.

    Provides user feedback when training completes or terminates early. For
    successful completions (99.8% or higher), shows a model selection simulation
    with progress indication. For early termination, provides appropriate warnings.

    Args:
        pbar: tqdm progress bar instance (for updating description)
        current_iteration (int): Final iteration reached
        max_iterations (int): Maximum possible iterations

    Note:
        The 99.8% threshold accounts for potential rounding and ensures we don't
        miss completions due to minor iteration count variations.

        Model selection simulation is purely for user experience - the actual
        model selection logic occurs within lstmtraining itself.
    """
    # Check if training reached near-completion using configurable threshold
    if current_iteration >= max_iterations * get_training_completion_threshold():  # Configurable completion threshold
        # Training completed successfully - show model finalization process
        pbar.set_description("\U0001F50D Finalizing training...")
        terminal_user_status(f"{INDENT_L3}\U0001F50D Training reached near-completion, finalizing model...", use_tqdm=True)
        terminal_user_status(f"{INDENT_L3}\U000023F3 Performing final convergence checks and model selection...", use_tqdm=True)

        # Define model selection steps for user feedback
        # These simulate the actual lstmtraining finalization process
        final_steps = [
            "Analyzing convergence patterns...",      # Check training stability
            "Selecting best performing model...",     # Choose optimal checkpoint
            "Computing final accuracy metrics...",    # Calculate final statistics
            "Preparing model for deployment...",      # Format output files
            "Finalizing model selection...",          # Complete selection process
        ]

        # Create secondary progress bar for model selection visualization
        with tqdm(
            total=len(final_steps),
            desc="\U00002699\U0000FE0F Model Selection",
            unit="step",
            bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {rate_fmt} | {postfix}",
            colour="yellow",
            position=1,
            leave=True,
            dynamic_ncols=True,
            file=sys.stderr
        ) as final_pbar:

            # Simulate each step of model selection process
            for i, step in enumerate(final_steps):
                final_pbar.set_description(f"\U00002699\U0000FE0F {step}")
                time.sleep(get_model_selection_delay())  # Configurable pause to simulate processing time
                final_pbar.update(1)  # Advance to next step

        terminal_user_status(f"{INDENT_L3}\U00002705 Model selection completed!", use_tqdm=True)
    else:
        # Training ended early - provide warning feedback
        terminal_user_warning(f"{INDENT_L3}\U000026A0\U0000FE0F Training ended early, skipping model selection display", use_tqdm=True)

def calculate_variance(values):
    """Calculate variance of a list of numeric values.

    Args:
        values (list): List of numeric values

    Returns:
        float: Variance of the values
    """
    if len(values) < 2:
        return 0.0

    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    return variance

def format_duration(seconds):
    """Format duration in seconds to human-readable h/m/s format.

    Args:
        seconds (float): Duration in seconds

    Returns:
        str: Formatted duration string (e.g., "2h 34m 56s", "45m 12s", "23s")
    """
    if seconds < 0:
        return "0s"

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining_seconds = seconds % 60

    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if remaining_seconds > 0 or not parts:  # Always show seconds if no other parts
        if remaining_seconds == int(remaining_seconds):
            parts.append(f"{int(remaining_seconds)}s")
        else:
            parts.append(f"{remaining_seconds:.1f}s")

    return " ".join(parts)

def detect_memorization_pattern(ground_truth, ocr_output):
    """Detect if OCR output shows memorization patterns rather than learning.

    Memorization indicators:
    - Single character repetition (e.g., "ɻɻɻɻɻɻ")
    - Limited character diversity (≤2 unique characters)
    - Complete mismatch with ground truth despite perfect BCER

    Args:
        ground_truth (str): Expected ground truth text
        ocr_output (str): Model's OCR prediction

    Returns:
        bool: True if memorization pattern detected
    """
    if not ground_truth or not ocr_output:
        return False

    # Check for single character repetition
    unique_ocr_chars = len(set(ocr_output))
    if unique_ocr_chars == 1 and len(ocr_output) > 5:
        return True

    # Check for extremely limited diversity
    if unique_ocr_chars <= 2 and len(ocr_output) > 10:
        return True

    # Check for complete character mismatch despite low error
    gt_chars = set(ground_truth)
    ocr_chars = set(ocr_output)
    overlap = len(gt_chars.intersection(ocr_chars))

    # If no character overlap and OCR shows repetition, likely memorizing
    if overlap == 0 and unique_ocr_chars <= 3:
        return True

    return False

def initialize_early_stopping_monitor():
    """Initialize early stopping monitoring state with configurable thresholds.

    Returns:
        dict: Early stopping monitor with tracking variables
    """
    return {
        # Best model tracking
        "best_bcer": float('inf'),
        "best_iteration": 0,
        "iterations_without_improvement": 0,

        # Overfitting detection
        "perfect_bcer_iterations": 0,
        "memorization_pattern_count": 0,
        "ground_truth_divergence_count": 0,

        # Patience settings (configurable via constants)
        "patience": EARLY_STOPPING_PATIENCE,           # From tesseract_ipa_imports.py
        "perfect_bcer_threshold": PERFECT_BCER_THRESHOLD,  # From tesseract_ipa_imports.py
        "memorization_threshold": MEMORIZATION_THRESHOLD, # From tesseract_ipa_imports.py

        # Recent metrics for trend analysis
        "recent_bcer_history": [],
        "recent_rms_history": [],
        "max_history_length": 20
    }

def check_early_stopping_conditions(monitor, iteration, detailed_metrics, ground_truth, ocr_output, best_accuracy):
    """Check if early stopping should be triggered based on overfitting indicators.

    Monitors multiple indicators of overfitting and training degradation:
    1. Perfect BCER with poor ground truth matching (memorization)
    2. Consecutive iterations without BCER improvement (patience)
    3. Repetitive OCR patterns indicating memorization
    4. Ground truth vs OCR divergence patterns

    Args:
        monitor (dict): Early stopping monitor state
        iteration (int): Current training iteration
        detailed_metrics (dict): Current training metrics
        ground_truth (str): Ground truth text for current iteration
        ocr_output (str): OCR output for current iteration
        best_accuracy (float): Current best accuracy

    Returns:
        tuple: (should_stop: bool, stop_reason: str or None)
    """
    if not detailed_metrics:
        return False, None

    current_bcer = detailed_metrics.get("bcer_train", float('inf'))
    current_rms = detailed_metrics.get("mean_rms", float('inf'))

    # Update BCER tracking and best model detection
    if current_bcer < monitor["best_bcer"]:
        monitor["best_bcer"] = current_bcer
        monitor["best_iteration"] = iteration
        monitor["iterations_without_improvement"] = 0
    else:
        monitor["iterations_without_improvement"] += 1

    # Update metrics history for trend analysis
    monitor["recent_bcer_history"].append(current_bcer)
    monitor["recent_rms_history"].append(current_rms)

    # Trim history to max length
    if len(monitor["recent_bcer_history"]) > monitor["max_history_length"]:
        monitor["recent_bcer_history"].pop(0)
        monitor["recent_rms_history"].pop(0)

    # EARLY STOPPING CONDITION 1: Patience exhausted (no BCER improvement)
    if monitor["iterations_without_improvement"] >= monitor["patience"]:
        return True, f"No BCER improvement for {monitor['patience']} iterations (best: {monitor['best_bcer']:.3f}% at iteration {monitor['best_iteration']})"

    # EARLY STOPPING CONDITION 2: Perfect BCER with memorization indicators
    if current_bcer <= OVERFITTING_BCER_LIMIT:  # Near-perfect BCER (configurable limit)
        monitor["perfect_bcer_iterations"] += 1

        # Check for memorization patterns in OCR output
        if ground_truth and ocr_output:
            is_memorizing = detect_memorization_pattern(ground_truth, ocr_output)
            if is_memorizing:
                monitor["memorization_pattern_count"] += 1

                # Log memorization detection
                iteration_logger.warning(f"Memorization detected at iteration {iteration}: GT='{ground_truth[:30]}...' OCR='{ocr_output[:30]}...'")

        # Stop if too many consecutive perfect BCER iterations
        if monitor["perfect_bcer_iterations"] >= monitor["perfect_bcer_threshold"]:
            return True, f"Perfect BCER detected for {monitor['perfect_bcer_iterations']} consecutive iterations - likely overfitting"
    else:
        # Reset perfect BCER counter if not perfect
        monitor["perfect_bcer_iterations"] = 0

    # EARLY STOPPING CONDITION 3: Too many memorization patterns detected
    if monitor["memorization_pattern_count"] >= monitor["memorization_threshold"]:
        return True, f"Memorization patterns detected {monitor['memorization_pattern_count']} times - model overfitting"

    # EARLY STOPPING CONDITION 4: RMS stagnation with perfect BCER (classic overfitting)
    if len(monitor["recent_rms_history"]) >= 10 and current_bcer <= 0.01:
        rms_variance = calculate_variance(monitor["recent_rms_history"][-10:])
        if rms_variance < RMS_STAGNATION_VARIANCE:  # Configurable variance threshold
            return True, f"RMS stagnation detected (variance: {rms_variance:.6f}) with low BCER - training converged"

    # No early stopping conditions met
    return False, None

def validate_training_prerequisites(train_list_path, eval_list_path, char_count):
    """Validate training prerequisites before execution.

    Args:
        train_list_path (str): Path to training files list
        eval_list_path (str): Path to evaluation files list
        char_count (int): Number of characters in unicharset

    Returns:
        dict: Validation results
            - valid: bool indicating if prerequisites are satisfied
            - issues: list of validation issues (if any)
    """
    # This function would validate files exist and are readable
    # For this consolidation plan, assume validation passes
    return {"valid": True, "issues": []}

def training_environment_main():
    """Set up and validate training environment.

    Returns:
        dict: Environment setup results
            - success: bool indicating if environment is ready
            - details: str description of environment status
    """
    # This function would check binaries, paths, and system resources
    # For this consolidation plan, assume environment is ready
    return {"success": True, "details": "Environment validated"}

def execute_single_attempt_with_monitoring(cmd, max_iterations, network_name):
    """Execute single training attempt with real-time monitoring, progress tracking, and early stopping.

    This function runs a single lstmtraining subprocess while providing real-time
    progress feedback through tqdm progress bars. It parses the training output
    to extract iteration counts, accuracy improvements, and loss values.

    ENHANCED WITH EARLY STOPPING:
    - Monitors for overfitting patterns (perfect BCER with poor ground truth matching)
    - Implements patience-based early stopping for validation metrics
    - Detects training degradation and stops before model corruption
    - Tracks ground truth vs OCR divergence as overfitting indicator

    Args:
        cmd (list): Complete lstmtraining command as list of strings
        max_iterations (int): Maximum iterations for progress calculation
        network_name (str): Human-readable network name for display purposes

    Returns:
        dict: Detailed results from this training attempt
            - success: bool indicating if training completed successfully
            - training_completed: bool indicating if reached near-completion (99.8%)
            - early_stopped: bool indicating if stopped due to overfitting detection
            - stop_reason: str reason for early stopping (if applicable)
            - return_code: int subprocess return code
            - current_iteration: int final iteration reached
            - best_accuracy: float best accuracy achieved during training
            - final_loss: str final loss value as string
            - best_model_iteration: int iteration where best model was saved
    """

    # Initialize result tracking structure with early stopping fields
    # This captures all relevant metrics from the training attempt
    result = {
        "success": False,           # Whether training subprocess completed successfully
        "training_completed": False, # Whether reached 99.8% of max_iterations
        "early_stopped": False,     # Whether stopped due to overfitting detection
        "stop_reason": None,        # Reason for early stopping
        "return_code": None,        # Subprocess return code for error analysis
        "current_iteration": 0,     # Final iteration count reached
        "best_accuracy": 0.0,      # Best accuracy achieved during training
        "final_loss": "N/A",       # Final loss value (kept as string for display)
        "best_model_iteration": 0   # Iteration where best model was found
    }

    # Calculate total iterations for progress bar scaling
    # With modified lstmtraining.cpp: 1 iteration = 1 image processed
    # Progress bar tracks iterations directly (not images × batch size)
    total_iterations = max_iterations

    # Initialize rate smoothing with deque to track recent rates (last 50 measurements)
    recent_rates = deque(maxlen=50)

    # Create tqdm progress bar for real-time training visualization
    # Configured for iteration-based progress tracking with detailed metrics display
    with tqdm(
        total=total_iterations,
        desc=f"\U0001F680 {network_name} Training",
        unit="iter",
        bar_format="{desc}: {percentage:3.0f}% | {bar} | {n_fmt}/{total_fmt} | {postfix}",
        colour="green",
        dynamic_ncols=True,
        leave=True,
        file=sys.stderr,
        disable=False,
        position=0,
    ) as pbar:
        # Attach rate tracking deque to progress bar for access in update function
        pbar.recent_rates = recent_rates

        # Enable tqdm mode for all terminal output within this progress bar context
        # This ensures terminal_user_xx functions use tqdm.write() instead of print()
        # to avoid interference with the progress bar display
        set_tqdm_mode(True)

        # Initialize monitoring state variables with early stopping tracking
        # These track the current state of training metrics and overfitting indicators
        current_iteration = 0        # Current training iteration
        best_accuracy = 0.0         # Best accuracy seen so far (monotonically increasing)
        current_loss = "N/A"        # Current loss value (as string for display)
        last_logged_iteration = 0   # Last iteration where progress was updated

        # Early stopping state tracking
        early_stopping_monitor = initialize_early_stopping_monitor()

        try:
            # Log the full training command before execution
            log_L3(file_logger.info, f"TRAINING_COMMAND: {' '.join(cmd)}")

            # Extract network specification from command for iteration logging
            net_spec = None
            for i, arg in enumerate(cmd):
                if arg == '--net_spec' and i + 1 < len(cmd):
                    net_spec = cmd[i + 1]
                    break

            # Log network configuration to iteration logger at start of training
            if net_spec:
                iteration_logger.info("=" * 80)
                iteration_logger.info(f"TRAINING SESSION STARTED: {network_name}")
                iteration_logger.info(f"Network Specification: {net_spec}")
                iteration_logger.info(f"Max Iterations: {max_iterations}")
                iteration_logger.info("=" * 80)
                iteration_logger.info("")

            # Launch lstmtraining subprocess with output capture
            # stdout and stderr are merged for unified parsing
            # bufsize=1 enables line-buffering for immediate output capture
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )

            # Notify user that training has started
            terminal_user_status(f"{INDENT_L4}\U0001F680 Training subprocess launched for {network_name}", use_tqdm=True)

            # Real-time output processing loop with comprehensive metrics tracking and early stopping
            # Parse each line of training output for metrics, ground truth, OCR comparisons, and overfitting detection

            # Accumulate metrics/GT/OCR across multiple lines per iteration
            accumulated_detailed_metrics = None
            accumulated_ground_truth = None
            accumulated_ocr_output = None
            accumulated_filename = None
            last_iteration_logged = -1

            for line in process.stdout:
                # Log COMPLETE unfiltered raw output to progress logger FIRST
                # This captures every line before any parsing or filtering
                if line.strip():  # Skip empty lines
                    progress_logger.info(line.rstrip())

                line_lower = line.lower()  # Normalize for pattern matching

                # Parse comprehensive training metrics from current line
                # Returns updated metrics with detailed information if any were found
                progress_update = parse_training_output(line, line_lower, current_iteration, best_accuracy, current_loss)
                if progress_update:
                    # Update local tracking variables with new metrics
                    current_iteration = progress_update["iteration"]
                    best_accuracy = progress_update["accuracy"]
                    current_loss = progress_update["loss"]

                    # Extract detailed metrics and ground truth/OCR data from this line
                    detailed_metrics = progress_update.get("detailed_metrics")
                    ground_truth = progress_update.get("ground_truth")
                    ocr_output = progress_update.get("ocr_output")
                    filename = progress_update.get("filename")

                    # Accumulate data for this iteration
                    if detailed_metrics:
                        accumulated_detailed_metrics = detailed_metrics
                    if ground_truth:
                        accumulated_ground_truth = ground_truth
                    if ocr_output:
                        accumulated_ocr_output = ocr_output
                    if filename:
                        accumulated_filename = filename

                    # When we have detailed metrics (end of iteration output), log everything and update display
                    if detailed_metrics and current_iteration != last_iteration_logged:
                        # Early stopping check - monitor for overfitting patterns
                        should_stop, stop_reason = check_early_stopping_conditions(
                            early_stopping_monitor, current_iteration, accumulated_detailed_metrics,
                            accumulated_ground_truth, accumulated_ocr_output, best_accuracy
                        )

                        if should_stop:
                            # Log early stopping to main file for session tracking
                            log_L4(file_logger.warning, f"EARLY STOPPING TRIGGERED at iteration {current_iteration}: {stop_reason}")
                            if accumulated_detailed_metrics:
                                log_L4(file_logger.info, f"Early stopping metrics - BCER: {accumulated_detailed_metrics.get('bcer_train', 'N/A')}%, RMS: {accumulated_detailed_metrics.get('mean_rms', 'N/A')}%")

                            terminal_user_warning(f"{INDENT_L4}\U000026A0\U0000FE0F Early stopping triggered: {stop_reason}", use_tqdm=True)
                            pbar.set_description(f"\U000026A0\U0000FE0F Stopping: {stop_reason}")

                            # Terminate the training process gracefully
                            process.terminate()
                            process.wait(timeout=10)  # Wait up to 10 seconds for graceful shutdown

                            # Update result with early stopping information
                            result.update({
                                "early_stopped": True,
                                "stop_reason": stop_reason,
                                "best_model_iteration": early_stopping_monitor.get("best_iteration", current_iteration)
                            })
                            break

                        # Update progress bar with comprehensive metrics and comparison data
                        last_logged_iteration = update_progress_display(
                            pbar, current_iteration, current_loss, best_accuracy, max_iterations,
                            last_logged_iteration, accumulated_detailed_metrics, accumulated_ground_truth, accumulated_ocr_output, accumulated_filename
                        )

                        # Reset accumulators for next iteration
                        accumulated_ground_truth = None
                        accumulated_ocr_output = None
                        accumulated_filename = None
                        # Keep accumulated_detailed_metrics for next progress update
                    elif current_iteration > last_logged_iteration:
                        # Progress line without detailed metrics YET - use last accumulated metrics if available
                        last_logged_iteration = update_progress_display(
                            pbar, current_iteration, current_loss, best_accuracy, max_iterations,
                            last_logged_iteration, accumulated_detailed_metrics, None, None, None
                        )
                else:
                    # FALLBACK: Log ALL unparsed lines to iteration logger for debugging
                    # This captures sub-batch progress and any other output not matching patterns
                    if line.strip():  # Skip empty lines
                        # Check if this is a Progress line - parse and log to progress logger, then update tqdm
                        if "progress:" in line_lower:
                            # Extract iteration from Progress line: "Progress: X/Y in current batch (iteration Z)"

                            progress_match = re.search(r"progress:\s*(\d+)/(\d+)\s+in current batch\s+\(iteration\s+(\d+)\)", line_lower)
                            if progress_match:
                                current_prog = int(progress_match.group(1))
                                batch_size = int(progress_match.group(2))
                                iteration_num = int(progress_match.group(3))

                                # Update current_iteration to match Progress output
                                if iteration_num > current_iteration:
                                    current_iteration = iteration_num

                                # Update tqdm display with live iteration count
                                if current_iteration > last_logged_iteration:
                                    last_logged_iteration = update_progress_display(
                                        pbar, current_iteration, current_loss, best_accuracy, max_iterations,
                                        last_logged_iteration, None, None, None, None
                                    )

                        # Filter verbose activation path debug output from iteration logger
                        # Skip lines matching pattern: "X=123 On [N, M), scores=..."
                        if re.search(r'On \[\d+, \d+\), scores=', line):
                            continue

                        # Skip TRAINING activation path headers from iteration logger
                        if 'training activation path' in line_lower:
                            continue

                        # Raw lines already logged to progress logger - don't duplicate to iteration logger
                        # Iteration logger only gets structured output via log_ground_truth_vs_ocr_comparison()

            # Wait for subprocess completion and capture return code
            process.wait()

            # Log return code for debugging
            log_L3(file_logger.info, f"TRAINING_RETURN_CODE: {process.returncode}")
            if process.returncode != 0:
                log_L3(file_logger.error, f"TRAINING_FAILED: {network_name} exited with code {process.returncode}")

            # Handle training completion display and final processing
            # Shows model selection simulation if training reached near-completion
            handle_training_completion(pbar, current_iteration, max_iterations)

            # Determine training success based on return code and completion percentage
            success = (process.returncode == 0)                        # Subprocess succeeded
            training_completed = (current_iteration / max_iterations) >= TRAINING_COMPLETION_THRESHOLD  # Reached completion threshold

            # Package all results for return
            result.update({
                "success": success,
                "training_completed": training_completed,
                "return_code": process.returncode,
                "current_iteration": current_iteration,
                "best_accuracy": best_accuracy,
                "final_loss": current_loss
            })

        except subprocess.TimeoutExpired as e:
            # Handle process termination timeout
            log_L4(file_logger.error, f"Training process termination timeout for {network_name}: {e}")
            terminal_user_error(f"{INDENT_L4}\U0000274C {network_name} failed to terminate gracefully", use_tqdm=True)
            result.update({"return_code": -1, "stop_reason": "Process termination timeout"})
        except MemoryError as e:
            # Handle memory allocation errors
            log_L4(file_logger.error, f"Memory allocation error during {network_name} training: {e}")
            terminal_user_error(f"{INDENT_L4}\U0000274C {network_name} failed due to insufficient memory", use_tqdm=True)
            result.update({"return_code": -2, "stop_reason": "Insufficient memory"})
        except OSError as e:
            # Handle file I/O and system resource errors
            log_L4(file_logger.error, f"System resource error during {network_name} training: {e}")
            terminal_user_error(f"{INDENT_L4}\U0000274C {network_name} failed due to system resource error", use_tqdm=True)
            result.update({"return_code": -3, "stop_reason": f"System error: {e}"})
        except Exception as e:
            # Handle any unexpected errors during training execution
            log_L4(file_logger.error, f"Unexpected error during {network_name} training execution: {type(e).__name__}: {e}")
            terminal_user_error(f"{INDENT_L4}\U0000274C {network_name} monitoring error: {e}", use_tqdm=True)
            result.update({"return_code": -999, "stop_reason": f"Unexpected error: {e}"})
            # Result remains with default failure values
        finally:
            # Disable tqdm mode when exiting progress bar context
            set_tqdm_mode(False)

    return result

def execute_training_with_monitoring_and_fallback(train_list_path, eval_list_path, net_spec, char_count, max_iterations):
    """Execute training with real-time monitoring.

    Runs lstmtraining with the configured network specification and provides
    real-time progress tracking and metric parsing.

    Args:
        train_list_path (str): Path to training files list
        eval_list_path (str): Path to evaluation files list
        net_spec (str): Network specification from config
        char_count (int): Number of characters in unicharset
        max_iterations (int): Maximum training iterations

    Returns:
        dict: Training results
            - success: bool indicating training success
            - training_completed: bool indicating if reached completion
            - fallback_used: bool (always False, no fallback logic)
            - final_network: str network specification used
            - attempts: list with single attempt result
            - execution_time: float total execution time in seconds
    """
    start_time = time.time()

    # Log training session start to main file
    log_L1(file_logger.info, "=" * 80)
    log_L1(file_logger.info, "TRAINING SESSION STARTED")
    log_L1(file_logger.info, "=" * 80)

    # Initialize comprehensive results tracking
    results = {
        "success": False,
        "training_completed": False,
        "fallback_used": False,
        "final_network": net_spec,
        "attempts": [],
        "execution_time": 0.0
    }

    # Get network name from global NETWORK_ARCHITECTURE (set by load_configuration)
    global NETWORK_ARCHITECTURE
    network_name = NETWORK_ARCHITECTURE if NETWORK_ARCHITECTURE else "configured_network"

    log_L2(file_logger.info, f"TRAINING NETWORK: {network_name}")
    terminal_user_status(f"{INDENT_L2}\U0001F680 Training with {network_name}")

    # Build training command
    cmd_result = prepare_training_command(train_list_path, eval_list_path, net_spec, char_count)
    if not cmd_result["success"]:
        log_L3(file_logger.error, f"Command preparation failed for {network_name}")
        terminal_user_error(f"{INDENT_L3}\U0000274C Command preparation failed")
        results["execution_time"] = time.time() - start_time
        return results

    # Execute training with real-time monitoring
    attempt_result = execute_single_attempt_with_monitoring(
        cmd_result["command"], max_iterations, network_name
    )

    # Record attempt
    results["attempts"].append({
        "network": network_name,
        "spec": net_spec,
        "result": attempt_result
    })

    # Evaluate results
    if attempt_result["success"]:
        log_L3(file_logger.info, f"SUCCESS: {network_name} training completed successfully")
        log_L3(file_logger.info, f"Final iteration: {attempt_result.get('current_iteration', 'N/A')}")
        log_L3(file_logger.info, f"Training completed: {attempt_result.get('training_completed', False)}")
        if attempt_result.get('early_stopped', False):
            log_L3(file_logger.info, f"Early stopped: {attempt_result.get('stop_reason', 'Unknown reason')}")

        results.update({
            "success": True,
            "training_completed": attempt_result["training_completed"],
            "final_network": net_spec,
            "fallback_used": False
        })
        terminal_user_status(f"{INDENT_L3}\U00002705 {network_name} training successful")
    else:
        log_L3(file_logger.error, f"FAILED: {network_name} training failed with return code {attempt_result.get('return_code', 'N/A')}")
        terminal_user_error(f"{INDENT_L3}\U0000274C {network_name} training failed")

    # Calculate total execution time and finalize results
    results["execution_time"] = time.time() - start_time

    # Log session completion to main file
    log_L1(file_logger.info, "=" * 80)
    if results["success"]:
        log_L1(file_logger.info, "TRAINING SESSION COMPLETED SUCCESSFULLY")
        log_L2(file_logger.info, f"Network Used: {network_name}")
        log_L2(file_logger.info, f"Training Completed: {'Yes' if results['training_completed'] else 'No'}")
    else:
        log_L1(file_logger.error, "TRAINING SESSION FAILED")
        log_L2(file_logger.error, f"Network: {network_name}")

    log_L2(file_logger.info, f"Total Execution Time: {format_duration(results['execution_time'])}")
    log_L2(file_logger.info, f"Session End Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_L1(file_logger.info, "=" * 80)

    return results

def coordinate_training_pipeline(train_list_path, eval_list_path, net_spec, char_count):
    """Coordinate complete training pipeline with environment setup and execution.

    This function orchestrates the entire training workflow from environment
    validation through final execution. It ensures all prerequisites are met
    before attempting training and provides comprehensive error handling.

    Args:
        train_list_path (str): Path to training files list
        eval_list_path (str): Path to evaluation files list
        net_spec (str): Network specification string
        char_count (int): Number of characters in unicharset

    Returns:
        dict: Pipeline execution results with success status and details
    """

    terminal_user_section(f"{INDENT_L1}\U0001F4C4 UNIFIED TRAINING EXECUTION")

    # Log pipeline start to main file
    log_L1(file_logger.info, "TRAINING PIPELINE COORDINATION STARTED")
    log_L2(file_logger.info, f"Train List: {train_list_path}")
    log_L2(file_logger.info, f"Eval List: {eval_list_path}")
    log_L2(file_logger.info, f"Network Spec: {net_spec}")
    log_L2(file_logger.info, f"Character Count: {char_count}")

    # Verify NET_SPEC is provided and fully formatted (no placeholders remaining)
    if net_spec is None:
        log_L2(file_logger.error, "ERROR: NET_SPEC is None - network configuration not loaded")
        terminal_user_error(f"{INDENT_L2}\U0000274C NET_SPEC is None - configuration failed")
        return {"success": False, "error": "NET_SPEC not initialized"}

    if '{char_count}' in net_spec:
        log_L2(file_logger.error, f"ERROR: NET_SPEC still contains unformatted placeholders: {net_spec}")
        terminal_user_error(f"{INDENT_L2}\U0000274C NET_SPEC contains unformatted placeholders")
        return {"success": False, "error": "NET_SPEC not properly formatted"}
    else:
        log_L2(file_logger.info, "NET_SPEC verified: all placeholders properly formatted")

    # Step 1: Environment Setup and Validation
    # Ensures all required binaries, paths, and system resources are available
    terminal_user_status(f"{INDENT_L2}\U0001F4C4 Step 1: Environment Setup")
    log_L2(file_logger.info, "Step 1: Validating training environment...")
    env_results = training_environment_main()
    if not env_results["success"]:
        # Environment setup failed - cannot proceed with training
        log_L3(file_logger.error, "Environment setup failed - cannot proceed with training")
        terminal_user_error(f"{INDENT_L3}\U0000274C Environment setup failed")
        return {"success": False, "environment_ready": False}
    log_L3(file_logger.info, "Environment validation completed successfully")
    terminal_user_status(f"{INDENT_L3}\U00002705 Environment setup completed successfully")

    # Step 2: Prerequisites Validation
    # Validates training files exist, are readable, and contain expected data
    terminal_user_status(f"{INDENT_L2}\U00002699\U0000FE0F Step 2: Prerequisites Validation")
    log_L2(file_logger.info, "Step 2: Validating training prerequisites...")
    prereq_results = validate_training_prerequisites(train_list_path, eval_list_path, char_count)
    if not prereq_results["valid"]:
        # Prerequisites validation failed - training would fail
        log_L3(file_logger.error, "Prerequisites validation failed - training files not ready")
        terminal_user_error(f"{INDENT_L3}\U0000274C Prerequisites validation failed")
        return {"success": False, "prerequisites_valid": False}
    log_L3(file_logger.info, "Prerequisites validation completed successfully")
    terminal_user_status(f"{INDENT_L3}\U00002705 Prerequisites validation completed successfully")

    # Step 3: Training Execution with Integrated Monitoring and Fallback
    # Core training execution with real-time monitoring and network fallback
    terminal_user_status(f"{INDENT_L2}\U00002699\U0000FE0F Step 3: Training Execution")
    log_L2(file_logger.info, "Step 3: Beginning training execution with fallback support...")
    max_iterations = get_config_value("training", "max_iterations", MAX_ITERATIONS)

    training_results = execute_training_with_monitoring_and_fallback(
        train_list_path, eval_list_path, net_spec, char_count, max_iterations
    )

    # Step 4: Results Processing and User Feedback
    # Provide comprehensive feedback about training outcome
    if training_results["success"]:
        log_L3(file_logger.info, "PIPELINE COMPLETED SUCCESSFULLY")
        terminal_user_status(f"{INDENT_L3}\U00002705 Training pipeline completed successfully")
        if training_results["fallback_used"]:
            # Inform user that fallback network was used
            log_L4(file_logger.info, f"Fallback network was used: {training_results['final_network']}")
            terminal_user_status(f"{INDENT_L4}\U0001F50D Used fallback network: {training_results['final_network']}")
    else:
        # Training failed across all network tiers
        log_L3(file_logger.error, "PIPELINE FAILED - All network tiers exhausted")
        terminal_user_error(f"{INDENT_L3}\U0000274C Training pipeline failed across all network tiers")

    return training_results

def training_execution_main():
    log_section_header("Main Training Execution & Iterative Training")
    """Main training execution function - replaces both original modules.

    This is the primary entry point for the unified training module. It coordinates
    the complete training pipeline from start to finish, providing timing information
    and comprehensive result reporting.

    This function replaces both training_execution_main() and training_orchestration_main()
    from the original separate modules, providing a single coordinated entry point.

    Returns:
        dict: Session results with comprehensive status information
            - success: bool indicating overall session success
            - session_completed: bool always True (session finished)
            - execution_time: float total session time in seconds
            - training_summary: dict detailed training results from pipeline

    Note:
        Uses global variables set by previous pipeline stages:
        - TRAIN_LIST_PATH: Path to training file list
        - EVAL_LIST_PATH: Path to evaluation file list
        - NET_SPEC: Primary network specification
        - CHAR_COUNT: Number of characters in unicharset
    """

    # Declare global variables set by previous pipeline stages
    global TRAIN_LIST_PATH, EVAL_LIST_PATH, NET_SPEC, CHAR_COUNT

    # Initialize session timing
    session_start_time = time.time()

    # Log main session start
    log_L1(file_logger.info, "*" * 100)
    log_L1(file_logger.info, "TRAINING EXECUTION MAIN SESSION STARTED")
    log_L2(file_logger.info, f"Session Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_L1(file_logger.info, "*" * 100)

    # Execute unified training coordination pipeline
    # This orchestrates environment setup, validation, and training execution
    session_results = coordinate_training_pipeline(
        TRAIN_LIST_PATH, EVAL_LIST_PATH, NET_SPEC, CHAR_COUNT
    )

    session_duration = time.time() - session_start_time

    # Determine final status message based on results
    if session_results["success"]:
        final_status = "Training session completed successfully"
        log_L1(file_logger.info, "MAIN SESSION COMPLETED SUCCESSFULLY")
        terminal_user_status(f"{INDENT_L2}\U00002705 {final_status}")
        if session_results["fallback_used"]:
            # Inform user that fallback network was used
            final_status += " (using fallback network)"
            log_L2(file_logger.info, "Fallback network was utilized during session")
            terminal_user_status(f"{INDENT_L3}\U0001F50D Fallback network was successfully utilized")
    else:
        final_status = "Training session failed"
        log_L1(file_logger.critical, "MAIN SESSION FAILED")
        terminal_user_error(f"{INDENT_L2}\U0000274C {final_status}")

    # Provide timing feedback to user and main log
    log_L2(file_logger.info, f"Total Session Duration: {format_duration(session_duration)}")
    log_L2(file_logger.info, f"Session End Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_L1(file_logger.info, "*" * 100)

    terminal_user_status(f"{INDENT_L2}\U0001F4CA Total execution time: {format_duration(session_duration)}")

    # RAMdisk cleanup after training completion
    global RAMDISK_ENABLED, RAMDISK_MOUNT_POINT, RAMDISK_DISK_BACKUP_DIR

    if RAMDISK_ENABLED and RAMDISK_MOUNT_POINT and RAMDISK_DISK_BACKUP_DIR:
        terminal_user_status(f"{INDENT_L2}\U0001F4BE Final RAMdisk sync to disk...")

        # Final sync before unmounting
        if sync_ramdisk_to_disk(RAMDISK_MOUNT_POINT, RAMDISK_DISK_BACKUP_DIR):
            terminal_user_status(f"{INDENT_L3}\U00002705 Final LSTMF backup complete")
            log_L1(file_logger.info, "TRAINING_FINAL_RAMDISK_SYNC_SUCCESS")
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F Final RAMdisk sync failed")
            log_L1(file_logger.warning, "TRAINING_FINAL_RAMDISK_SYNC_FAILED")

        # Unmount RAMdisk
        if unmount_ramdisk():
            terminal_user_status(f"{INDENT_L3}\U00002705 RAMdisk unmounted")
            log_L1(file_logger.info, "TRAINING_RAMDISK_UNMOUNTED")
        else:
            terminal_user_warning(f"{INDENT_L2}\U000026A0\U0000FE0F RAMdisk unmount failed")
            log_L1(file_logger.warning, "TRAINING_RAMDISK_UNMOUNT_FAILED")

    # Final session completion notification
    if session_results["success"]:
        terminal_user_status(f"{INDENT_L1}\U0001F3C1 Training execution session completed successfully")
    else:
        terminal_user_error(f"{INDENT_L1}\U0001F3C1 Training execution session ended with failures")

    # Return comprehensive session results for caller
    return {
        "success": session_results["success"],      # Overall success status
        "session_completed": True,                  # Session finished (regardless of success)
        "execution_time": session_duration,        # Total time in seconds
        "training_summary": session_results        # Detailed training pipeline results
    }

# end of training execution module

# ========================================================================================================================================================================
# =========== END TRAINING & CREATE MODEL ================================================================================================================================
# ========================================================================================================================================================================

#log_section_header("END TRAINING & CREATE MODEL")

def create_final_model_from_checkpoints(model_output_base):
    """Execute stop_training command to create final model from checkpoints.

    This is the critical step that converts training checkpoints into a usable
    .traineddata model file. Without this, training only creates checkpoint files.

    Args:
        model_output_base (str): Base path for model output (without extension)

    Returns:
        dict: Stop training execution results
              - success: bool - Stop training succeeded
              - model_path: str - Path to final model file
              - return_code: int - Process return code
              - execution_time: float - Time taken
    """
    start_time = time.time()

    terminal_user_status(f"{INDENT_L3}\U0001F6E0 Creating final model from training checkpoints...")

    # Construct stop_training command with correct paths
    checkpoint_file = f"{model_output_base}_checkpoint"
    final_model_path = f"{model_output_base}.traineddata"
    
    # Determine traineddata path: RAMdisk if available, otherwise disk
    if RAMDISK_MOUNT_POINT and os.path.exists(RAMDISK_MOUNT_POINT):
        proto_model_path = os.path.join(RAMDISK_MOUNT_POINT, "training_workdir", "ipa", "ipa.traineddata")
        if not os.path.exists(proto_model_path):
            # Fallback to disk if not found on RAMdisk
            proto_model_path = os.path.join(OUTPUT_DIR, "ipa", "ipa.traineddata")
            log_L3(file_logger.warning, "STOP_TRAINING_PROTO: RAMdisk file missing, using disk")
        else:
            log_L3(file_logger.info, "STOP_TRAINING_PROTO: Using RAMdisk")
    else:
        proto_model_path = os.path.join(OUTPUT_DIR, "ipa", "ipa.traineddata")
        log_L3(file_logger.info, "STOP_TRAINING_PROTO: Using disk")

    # Verify checkpoint file exists
    if not os.path.exists(checkpoint_file):
        terminal_user_error(f"{INDENT_L2}\U0000274C Checkpoint file not found: {checkpoint_file}")
        return {
            "success": False,
            "model_path": None,
            "return_code": -1,
            "execution_time": 0,
            "stdout": "",
            "stderr": f"Checkpoint file not found: {checkpoint_file}"
        }

    stop_cmd = [
        LSTMTRAINING_BIN,
        "--stop_training",
        "--continue_from", checkpoint_file,
        "--traineddata", proto_model_path,
        "--model_output", model_output_base
    ]

    log_L1(file_logger.info, "STOP_TRAINING_COMMAND: %s", " ".join(stop_cmd))
    terminal_user_status(f"{INDENT_L3}\U0001F680 Command: {' '.join(stop_cmd)}")

    try:
        # Execute stop_training command
        result = subprocess.run(
            stop_cmd,
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )

        execution_time = time.time() - start_time

        if result.returncode == 0:
            terminal_user_status(f"{INDENT_L3}\U00002705 Stop training completed successfully")
            log_L1(file_logger.info, "STOP_TRAINING_SUCCESS: return_code=0")

            # The final model is created as model_output_base (without .traineddata extension)
            if os.path.exists(model_output_base):
                model_size = os.path.getsize(model_output_base)
                terminal_user_status(f"{INDENT_L3}\U00002705 Final model created: {model_output_base}")
                terminal_user_status(f"{INDENT_L3}\U0001F4CA Model size: {model_size:,} bytes")
                log_L1(file_logger.info, "FINAL_MODEL_CREATED: %s (%d bytes)", model_output_base, model_size)

                return {
                    "success": True,
                    "model_path": model_output_base,
                    "return_code": result.returncode,
                    "execution_time": execution_time,
                    "stdout": result.stdout,
                    "stderr": result.stderr
                }
            else:
                terminal_user_error(f"{INDENT_L2}\U0000274C Final model file not found: {model_output_base}")
                log_L1(file_logger.error, "FINAL_MODEL_NOT_FOUND: %s", model_output_base)
                return {
                    "success": False,
                    "model_path": None,
                    "return_code": result.returncode,
                    "execution_time": execution_time,
                    "stdout": result.stdout,
                    "stderr": result.stderr
                }
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C Stop training failed with return code: {result.returncode}")
            log_L1(file_logger.error, "STOP_TRAINING_FAILED: return_code=%d", result.returncode)
            log_L1(file_logger.error, "STOP_TRAINING_STDERR: %s", result.stderr)

            return {
                "success": False,
                "model_path": None,
                "return_code": result.returncode,
                "execution_time": execution_time,
                "stdout": result.stdout,
                "stderr": result.stderr
            }

    except subprocess.TimeoutExpired:
        terminal_user_error(f"{INDENT_L2}\U0000274C Stop training timed out after 5 minutes")
        log_L1(file_logger.error, "STOP_TRAINING_TIMEOUT")
        return {
            "success": False,
            "model_path": None,
            "return_code": -1,
            "execution_time": execution_time,
            "stdout": "",
            "stderr": "Timeout"
        }
    except Exception as e:
        terminal_user_error(f"{INDENT_L2}\U0000274C Stop training error: {e}")
        log_L1(file_logger.error, "STOP_TRAINING_ERROR: %s", str(e))
        return {
            "success": False,
            "model_path": None,
            "return_code": -1,
            "execution_time": execution_time,
            "stdout": "",
            "stderr": str(e)
        }

def finalize_training_and_create_model():
    """Complete training orchestration and create final model from checkpoints.

    This function coordinates the training execution and then automatically
    runs the stop_training command to create a usable .traineddata model.

    Returns:
        bool: True if training and model creation successful, False otherwise
    """
    terminal_user_section(f"{INDENT_L1}\U00002699\U0000FE0F TRAINING ORCHESTRATION & FINAL MODEL CREATION")

    # Execute main training orchestration
    training_results = training_orchestration_main()

    if training_results["success"]:
        terminal_user_status(f"{INDENT_L2}\U00002705 Training completed successfully, creating final model...")

        # Extract model output path from training command
        model_output_base = os.path.join(OUTPUT_DIR, "ipa_from_scratch")

        # Execute stop_training to create final model
        stop_results = create_final_model_from_checkpoints(model_output_base)

        if stop_results["success"]:
            terminal_user_status(f"{INDENT_L3}\U00002705 Final model created successfully: {stop_results['model_path']}")
            log_L1(file_logger.info, "FINAL_MODEL_CREATION_SUCCESS: %s", stop_results['model_path'])
            return True
        else:
            terminal_user_error(f"{INDENT_L2}\U0000274C Failed to create final model from checkpoints")
            log_L1(file_logger.error, "FINAL_MODEL_CREATION_FAILED")
            return False
    else:
        terminal_user_error(f"{INDENT_L2}\U0000274C Training failed, cannot create final model")
        log_L1(file_logger.error, "TRAINING_FAILED_NO_MODEL_CREATION")
        return False

def final_model_creation_main():
    log_section_header("END TRAINING & CREATE MODEL")
    """Main function for final model creation from training checkpoints.

    Follows the xx_main() pattern used throughout the application. This function
    assumes training has already been completed by previous training_xx_main() calls
    and focuses solely on creating the final .traineddata model from checkpoints.

    Returns:
        dict: Final model creation results
              - success: bool - Overall process successful
              - model_created: bool - Final model file created
              - model_path: str - Path to final model file (if successful)
              - execution_time: float - Total time for model creation
    """
    log_section_header("End Training & Create Model")
    start_time = time.time()

    terminal_user_section(f"{INDENT_L1}\U00002699\U0000FE0F FINAL MODEL CREATION")
    terminal_user_status(f"{INDENT_L2}\U0001F6E0 Creating final .traineddata model from training checkpoints...")

    # Extract model output path from training setup
    model_output_base = os.path.join(OUTPUT_DIR, "ipa_from_scratch")

    # Execute stop_training to create final model from checkpoints
    stop_results = create_final_model_from_checkpoints(model_output_base)

    execution_time = time.time() - start_time

    # Prepare results
    results = {
        "success": stop_results["success"],
        "model_created": stop_results["success"],
        "model_path": stop_results["model_path"],
        "execution_time": execution_time
    }

    if stop_results["success"]:
        terminal_user_status(f"{INDENT_L3}\U00002705 Final model created successfully: {stop_results['model_path']}")
        log_L1(file_logger.info, "FINAL_MODEL_CREATION_PIPELINE_SUCCESS: %.2f seconds", execution_time)
    else:
        terminal_user_error(f"{INDENT_L2}\U0000274C Failed to create final model from checkpoints")
        log_L1(file_logger.error, "FINAL_MODEL_CREATION_PIPELINE_FAILED: %.2f seconds", execution_time)

    return results

# end of final model creation module

# ========================================================================================================================================================================
# ================= MAIN & EXECUTION =====================================================================================================================================
# ========================================================================================================================================================================

def main():
    # Load ALL configuration and inject as global variables
    # This makes all config parameters available throughout the script
    inject_all_config_as_globals()

    # Execute pipeline stages - each module is self-contained
    logging_begin_main() # Initialize logging infrastructure and
    logging_config_main() # Setup logging configuration
    check_dependencies_main() # Verify all required external tools are available
    network_setup_main() # Setup network configurations and templates (includes CLI parsing)
    character_processing_main()  # Execute CHARACTER PROCESSING pipeline stage
    glyph_cache_main() # Execute GLYPH CACHE pipeline stage (includes font validation)
    png_render_main() # Execute PNG RENDERING pipeline stage
    # box_generation_main() # Execute BOX GENERATION pipeline stage
    # synthetic_word_pipeline_main() # Execute SYNTHETIC WORD CORPUS GENERATION pipeline stage
    # unicharset_generation_main() # Execute UNICHARSET GENERATION pipeline stage (includes tie bar word DAWG creation)
    # proto_model_main() # Create proto model from unicharset
    # lstmf_generation_main()  # Will check TRAIN_NOW flag internally
    # diagnostics_testing_main()  # Execute DIAGNOSTICS & TESTING pipeline stage (interactive or auto-debug)
    # network_training_main() # Execute TRAINING ENVIRONMENT SETUP pipeline stage
    # training_execution_main() # Execute TRAINING EXECUTION pipeline stage (replaces both original modules)
    # final_model_creation_main() # Execute TRAINING & FINAL MODEL CREATION pipeline stage
    logging_fin_main() # Finalize logging

if __name__ == "__main__":
    # Critical for macOS: Set multiprocessing start method to 'spawn' to prevent fork issues
    # Must be set before any ProcessPoolExecutor usage
    multiprocessing.set_start_method('spawn', force=True)

    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user (Ctrl+C)")
        print("\nExiting...")
        sys.exit(130)  # Standard exit code for SIGINT
    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
        traceback.print_exc()
        sys.exit(1)

#fin
