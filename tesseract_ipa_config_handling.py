# Tesseract IPA Training Pipeline - Constants and Imports Module

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import datetime
import logging
import os
import subprocess
import sys
import yaml
import zoneinfo
from pathlib import Path

from tesseract_ipa_constants import *
from completeIPA_inventory_v9 import *

_TQDM_ACTIVE = False

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    yaml = None
    YAML_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    psutil = None
    PSUTIL_AVAILABLE = False


# ==================== Global state variables ====================
# Initialize _TQDM_ACTIVE to prevent NameError when get_tqdm_mode() is called before set_tqdm_mode()

def get_utility_state():
    """
    Get all utility functions and resolved execution flags in a single call.

    Returns a dictionary containing all utility functions and resolved config values
    that the main script needs, eliminating the need for repeated config lookups.

    Returns:
        dict: Complete utility state containing:
            - verbose_mode, debug_mode, print_mode, reset_mode, prompt_mode, train_now_mode, help_mode (resolved execution flags)
            - dry_run_mode, dry_run_fail_mode, dry_run_mixed_mode, dry_run_create_placeholders (dry-run flags)
            - All utility functions (set_tqdm_mode, get_tqdm_mode, etc.)
            - All logging functions (log_L1, log_L2, etc.)
            - All datetime functions (now_utc, now_utc_iso)
    """
    # Resolve execution flags once (includes dry-run flags)
    (verbose_mode, debug_mode, print_mode, reset_mode, prompt_mode, train_now_mode, help_mode,
     dry_run_mode, dry_run_fail_mode, dry_run_mixed_mode, dry_run_create_placeholders) = resolve_execution_flags()

    # Create pre-configured dry-run wrapper functions with flags already bound
    def file_op(operation_name, file_path, content=None, mode='w'):
        """Pre-configured file operation wrapper with dry-run flags already set."""
        return dry_run_file_operation(
            operation_name, file_path, content, mode,
            dry_run_mode, dry_run_fail_mode, dry_run_mixed_mode, dry_run_create_placeholders
        )
    
    def subprocess_call(operation_name, command):
        """Pre-configured subprocess wrapper with dry-run flags already set."""
        return dry_run_subprocess_call(
            operation_name, command,
            dry_run_mode, dry_run_fail_mode, dry_run_mixed_mode
        )
    
    def directory_op(operation_name, dir_path):
        """Pre-configured directory operation wrapper with dry-run flags already set."""
        return dry_run_directory_operation(
            operation_name, dir_path,
            dry_run_mode, dry_run_fail_mode, dry_run_mixed_mode
        )

    return {
        # Resolved execution flags
        'verbose_mode': verbose_mode,
        'debug_mode': debug_mode,
        'print_mode': print_mode,
        'reset_mode': reset_mode,
        'prompt_mode': prompt_mode,
        'train_now_mode': train_now_mode,
        'help_mode': help_mode,
        
        # Dry-run execution flags
        'dry_run_mode': dry_run_mode,
        'dry_run_fail_mode': dry_run_fail_mode,
        'dry_run_mixed_mode': dry_run_mixed_mode,
        'dry_run_create_placeholders': dry_run_create_placeholders,

        # Utility functions
        'set_tqdm_mode': set_tqdm_mode,
        'get_tqdm_mode': get_tqdm_mode,
        'indent_multiline': indent_multiline,
        'log_with_indent': log_with_indent,
        'log_L1': log_L1,
        'log_L2': log_L2,
        'log_L3': log_L3,
        'log_L4': log_L4,
        'now_utc': now_utc,
        'now_utc_iso': now_utc_iso,

        # Pre-configured dry-run helper functions (flags already bound)
        'file_operation': file_op,
        'subprocess_call': subprocess_call,
        'directory_operation': directory_op,

        # Raw dry-run helper functions (for manual flag control)
        'dry_run_file_operation': dry_run_file_operation,
        'dry_run_subprocess_call': dry_run_subprocess_call,
        'dry_run_directory_operation': dry_run_directory_operation,

        # System resource functions
        'get_system_resources': get_system_resources,
        'select_optimal_network_config': select_optimal_network_config,

        # Config functions
        'resolve_execution_flags': resolve_execution_flags,
        'show_help': show_help
    }

def resolve_execution_flags():
    """Resolve execution mode flags using hierarchical priority system.

    Resolution Order (highest to lowest priority):
    1. Command line flags (--verbose, --debug, --print, --reset, --prompt, --train-now, --help, --dry-run, etc.)
    2. Environment variables (TESSERACT_VERBOSE, TESSERACT_DRY_RUN, etc.)
    3. Config file defaults (modes.verbose, modes.debug, modes.dry_run, etc.)
    4. Hardcoded fallback defaults

    Returns:
        tuple: (verbose_mode, debug_mode, print_mode, reset_mode, prompt_mode, train_now_mode, help_mode,
                dry_run_mode, dry_run_fail_mode, dry_run_mixed_mode, dry_run_create_placeholders) boolean values

    Note:
        This function can be called before full config loading for early
        flag resolution, then again after config loading for final resolution.
    """
    # Try to load config for defaults (fail gracefully if not available)
    config_defaults = {}
    try:
        # Minimal config loading without full error handling for early resolution
        config_path = os.path.join(BASE_DIR, "ipa-config.yaml")
        if os.path.exists(config_path):
            import yaml
            with open(config_path, 'r', encoding='utf-8') as f:
                full_config = yaml.safe_load(f)
                # Follow priority hierarchy: custom.modes -> defaults.modes -> legacy modes
                if 'custom' in full_config and isinstance(full_config['custom'], dict):
                    config_defaults = full_config['custom'].get('modes', {})
                elif 'defaults' in full_config and isinstance(full_config['defaults'], dict):
                    config_defaults = full_config['defaults'].get('modes', {})
                else:
                    # Legacy format - direct modes section at root
                    config_defaults = full_config.get('modes', {})
    except Exception:
        # If config loading fails, use empty defaults (will fall back to hardcoded)
        config_defaults = {}

    # === VERBOSE MODE RESOLUTION ===
    verbose_mode = (
        # 1. Command line flags (highest priority)
        "--verbose" in sys.argv or
        "-v" in sys.argv or
        any(arg.startswith("--verbose") for arg in sys.argv) or
        # 2. Environment variables
        os.environ.get("TESSERACT_VERBOSE", "").lower() in ["1", "true", "yes", "verbose"] or
        # 3. Config file default
        config_defaults.get('verbose', VERBOSE_MODE)  # Use constant default
    )

    # === DEBUG MODE RESOLUTION ===
    debug_mode = (
        # 1. Command line flags (highest priority)
        "--debug" in sys.argv or
        "-d" in sys.argv or
        any(arg.startswith("--debug") for arg in sys.argv) or
        # 2. Environment variables
        os.environ.get("TESSERACT_DEBUG", "").lower() in ["1", "true", "yes", "debug"] or
        # 3. Config file default
        config_defaults.get('debug', DEBUG_MODE)  # Use constant default
    )

    # === PRINT MODE RESOLUTION ===
    print_mode = (
        # 1. Command line flags (highest priority)
        "--print" in sys.argv or
        "-p" in sys.argv or
        any(arg.startswith("--print") for arg in sys.argv) or
        # 2. Environment variables
        os.environ.get("TESSERACT_PRINT", "").lower() in ["1", "true", "yes", "print"] or
        # 3. Config file default
        config_defaults.get('print_logging', PRINT_MODE)  # Use constant default
    )

    # === RESET MODE RESOLUTION ===
    reset_mode = (
        # 1. Command line flags (highest priority)
        "--reset" in sys.argv or
        "-r" in sys.argv or
        any(arg.startswith("--reset") for arg in sys.argv) or
        # 2. Environment variables
        os.environ.get("TESSERACT_RESET", "").lower() in ["1", "true", "yes", "reset"] or
        # 3. Config file default
        config_defaults.get('reset', RESET_MODE)  # Use constant default
    )

    # === PROMPT MODE RESOLUTION ===
    prompt_mode = (
        # 1. Command line flags (highest priority)
        "--prompt" in sys.argv or
        any(arg.startswith("--prompt") for arg in sys.argv) or
        # 2. Environment variables
        os.environ.get("TESSERACT_PROMPT", "").lower() in ["1", "true", "yes", "prompt"] or
        # 3. Config file default
        config_defaults.get('prompt', False)  # Default to False if not in config
    )

    # === TRAIN-NOW MODE RESOLUTION ===
    train_now_mode = (
        # 1. Command line flags (highest priority)
        "--train-now" in sys.argv or
        any(arg.startswith("--train-now") for arg in sys.argv) or
        # 2. Environment variables
        os.environ.get("TESSERACT_TRAIN_NOW", "").lower() in ["1", "true", "yes"] or
        # 3. Config file default
        config_defaults.get('train_now', False)  # Default to False if not in config
    )

    # === HELP MODE RESOLUTION ===
    help_mode = (
        # 1. Command line flags (highest priority)
        "--help" in sys.argv or
        "-h" in sys.argv or
        any(arg.startswith("--help") for arg in sys.argv)
        # Note: No environment variable or config file support for help mode
    )

    # === DRY-RUN MODE RESOLUTION ===
    # Primary dry-run flag (enables dry-run without forcing success/failure)
    dry_run_mode = (
        # 1. Command line flags (highest priority)
        "--dry-run" in sys.argv or
        "--dryrun" in sys.argv or
        "--dry-run-fail" in sys.argv or  # Specific modes also enable general dry-run
        "--dry-run-pass-fail" in sys.argv or
        # 2. Environment variables
        os.environ.get("TESSERACT_DRY_RUN", "").lower() in ["1", "true", "yes", "dryrun"] or
        # 3. Config file default
        config_defaults.get('dry_run', DRY_RUN_MODE)  # Use constant default
    )

    # === DRY-RUN FAIL MODE RESOLUTION ===
    # Force all operations to fail (for testing error handling)
    dry_run_fail_mode = (
        # 1. Command line flags (highest priority)
        "--dry-run-fail" in sys.argv or
        # 2. Environment variables
        os.environ.get("TESSERACT_DRY_RUN_FAIL", "").lower() in ["1", "true", "yes"] or
        # 3. Config file default
        config_defaults.get('dry_run_fail', DRY_RUN_FAIL_MODE)  # Use constant default
    )

    # === DRY-RUN MIXED MODE RESOLUTION ===
    # Alternate between pass/fail (for testing error recovery)
    dry_run_mixed_mode = (
        # 1. Command line flags (highest priority)
        "--dry-run-pass-fail" in sys.argv or
        # 2. Environment variables
        os.environ.get("TESSERACT_DRY_RUN_MIXED", "").lower() in ["1", "true", "yes"] or
        # 3. Config file default
        config_defaults.get('dry_run_mixed', DRY_RUN_MIXED_MODE)  # Use constant default
    )

    # === DRY-RUN CREATE PLACEHOLDERS RESOLUTION ===
    # Whether to create placeholder files during dry-run (default: True)
    dry_run_create_placeholders = (
        # 1. Command line flags
        "--dry-run-create-placeholders" in sys.argv or
        "--dry-run-no-placeholders" not in sys.argv and (  # Only if NOT explicitly disabled
            # 2. Environment variables
            os.environ.get("TESSERACT_DRY_RUN_CREATE_PLACEHOLDERS", "1").lower() in ["1", "true", "yes"] or
            # 3. Config file default
            config_defaults.get('dry_run_create_placeholders', DRY_RUN_CREATE_PLACEHOLDERS)  # Use constant default
        )
    )

    return (verbose_mode, debug_mode, print_mode, reset_mode, prompt_mode, train_now_mode, help_mode,
            dry_run_mode, dry_run_fail_mode, dry_run_mixed_mode, dry_run_create_placeholders)

def show_help():
    """Display dynamic help information by detecting existing flags in the code."""
    print(f"\n{VERSION_TITLE}")
    print("=" * 80)
    print("USAGE:")
    print(f"{INDENT_L2}python3 {os.path.basename(__file__)} [OPTIONS]")
    print()
    print("DESCRIPTION:")
    print(f"{INDENT_L2}Complete LSTM training pipeline for IPA character recognition with")
    print(f"{INDENT_L2}comprehensive diagnostics, testing, and model creation capabilities.")
    print()
    print("OPTIONS:")

    # Dynamically detect flags by parsing the current module's source code
    source_lines = inspect.getsource(sys.modules[__name__]).split('\n')

    # Flag patterns to detect
    flag_info = {}

    for line in source_lines:
        line = line.strip()

        # Detect VERBOSE_MODE pattern
        if 'verbose_mode' in line and ('--verbose' in line or '"-v"' in line):
            flag_info['verbose'] = {
                'flags': ['--verbose', '-v'],
                'description': 'Terminal output will now in addition to progress updates include technical details added for diagnostics for terminal output. Terminal output will still be limited in comparison to full log file. This is to prevent terminal outputs from being spammed and overwhelming for users to keep track of',
                'env_var': 'TESSERACT_VERBOSE'
            }

        # Detect DEBUG_MODE pattern
        elif 'DEBUG_MODE' in line and ('--debug' in line or '"-d"' in line):
            flag_info['debug'] = {
                'flags': ['--debug', '-d'],
                'description': 'Automatically run diagnostics without user prompt asking if user wants to run diagnostic iterative training. Diagnostics are to test iterative training will successfully run and to test different network settings to determine best settings for user hardware. A hard exit after diagnostics will occur, and production training & creation of model will not occur.',
                'env_var': None
            }

        # Detect PRINT_MODE pattern
        elif 'PRINT_MODE' in line and ('--print' in line or '"-p"' in line):
            flag_info['print'] = {
                'flags': ['--print', '-p'],
                'description': 'Log all terminal output to timestamped log files. This works for both normal and verbose output modes. TO use with --verbose flag simply use --verbose and --print. Using only --print will generate standard terminal output.',
                'env_var': 'TESSERACT_PRINT'
            }

        # Detect help_mode pattern
        elif 'help_mode' in line and ('--help' in line or '"-h"' in line):
            flag_info['help'] = {
                'flags': ['--help', '-h'],
                'description': 'Display all flag options and exit - training script will not run.',
                'env_var': None
            }

        # Detect RESET_MODE pattern
        elif 'RESET_MODE' in line and '--reset' in line:
            flag_info['reset'] = {
                'flags': ['--reset'],
                'description': 'Clean previous training artifacts for fresh start (preserves log files for diagnostics)',
                'env_var': None
            }

        # Detect PROMPT_MODE pattern
        elif 'PROMPT_MODE' in line and '--prompt' in line:
            flag_info['prompt'] = {
                'flags': ['--prompt'],
                'description': 'Enable interactive checkpoints before major pipeline stages (use with --reset for step-by-step control)',
                'env_var': None
            }
        
        # Detect DRY_RUN_MODE patterns
        elif 'dry_run_mode' in line and '--dry-run' in line:
            flag_info['dry_run'] = {
                'flags': ['--dry-run', '--dryrun'],
                'description': 'Test pipeline without creating files or modifying system (syntax validation only)',
                'env_var': 'TESSERACT_DRY_RUN'
            }
        
        elif 'dry_run_fail_mode' in line and '--dry-run-fail' in line:
            flag_info['dry_run_fail'] = {
                'flags': ['--dry-run-fail'],
                'description': 'Dry-run mode forcing all operations to fail (tests error handling)',
                'env_var': 'TESSERACT_DRY_RUN_FAIL'
            }
        
        elif 'dry_run_mixed_mode' in line and '--dry-run-pass-fail' in line:
            flag_info['dry_run_mixed'] = {
                'flags': ['--dry-run-pass-fail'],
                'description': 'Dry-run mode alternating pass/fail (tests error recovery)',
                'env_var': 'TESSERACT_DRY_RUN_MIXED'
            }
        
        elif '--dry-run-no-placeholders' in line:
            flag_info['dry_run_placeholders'] = {
                'flags': ['--dry-run-create-placeholders', '--dry-run-no-placeholders'],
                'description': 'Control placeholder file creation during dry-run (default: create placeholders)',
                'env_var': 'TESSERACT_DRY_RUN_CREATE_PLACEHOLDERS'
            }

    # Display detected flags in a consistent format
    for flag_name, info in sorted(flag_info.items()):
        flags_str = ', '.join(info['flags'])
        print(f"{INDENT_L2}{flags_str:<20} {info['description']}")
        if info['env_var']:
            print(f"{INDENT_L3}(Environment: {info['env_var']})")

    print()
    print("EXAMPLES:")
    print(f"{INDENT_L2}# Basic execution:")
    print(f"{INDENT_L2}python3 {os.path.basename(__file__)}                    # Run full training pipeline")
    print(f"{INDENT_L2}python3 {os.path.basename(__file__)} --verbose          # Run with detailed output")
    print()
    print(f"{INDENT_L2}# Diagnostics and testing:")
    print(f"{INDENT_L2}python3 {os.path.basename(__file__)} --debug            # Run diagnostics, exit after completion")
    print(f"{INDENT_L2}python3 {os.path.basename(__file__)} --dry-run          # Test pipeline without file creation")
    print(f"{INDENT_L2}python3 {os.path.basename(__file__)} --dry-run --verbose  # Dry-run with detailed output")
    print()
    print(f"{INDENT_L2}# Advanced scenarios:")
    print(f"{INDENT_L2}python3 {os.path.basename(__file__)} --print --verbose  # Log detailed output to files")
    print(f"{INDENT_L2}python3 {os.path.basename(__file__)} --reset --prompt   # Clean start with checkpoints")
    print(f"{INDENT_L2}python3 {os.path.basename(__file__)} --train-now        # Skip file generation, use existing")
    print()
    print("PIPELINE STAGES:")
    print(f"{INDENT_L2}1. Dependency validation     7. LSTMF generation")
    print(f"{INDENT_L2}2. Network configuration     8. Proto model creation")
    print(f"{INDENT_L2}3. Character processing      9. Diagnostics & testing")
    print(f"{INDENT_L2}4. Glyph cache generation   10. Training environment setup")
    print(f"{INDENT_L2}5. Image rendering          11. Training execution")
    print(f"{INDENT_L2}6. BOX generation           12. Final model creation")
    print()
    print("For detailed documentation, see the script header comments.")
    print("=" * 80)


# end of utility state & cli flags resolution functions (utility state imports default modes & resoloution of cli flags)

# ==================== DRY-RUN HELPER FUNCTIONS ====================
# Wrapper functions for dry-run mode support

def dry_run_file_operation(operation_name, file_path, content=None, mode='w', 
                           dry_run_mode=False, dry_run_fail_mode=False, 
                           dry_run_mixed_mode=False, dry_run_create_placeholders=False):
    """
    Wrapper for file operations with dry-run support.
    
    Args:
        operation_name: Description of operation (e.g., "create_png", "write_box")
        file_path: Path to file being operated on
        content: Content to write (if applicable)
        mode: File open mode ('w', 'wb', 'a', etc.)
        dry_run_mode: If True, skip actual operation
        dry_run_fail_mode: If True, simulate operation failure
        dry_run_mixed_mode: If True, alternate pass/fail
        dry_run_create_placeholders: If True, create empty placeholder files
    
    Returns:
        bool: True if operation succeeded (or would succeed), False otherwise
    """
    global _DRY_RUN_MIX_COUNTER
    
    # Normal mode - perform actual operation
    if not dry_run_mode:
        try:
            if content is not None:
                with open(file_path, mode) as f:
                    f.write(content)
            return True
        except Exception as e:
            print(f"ERROR: {operation_name} failed: {e}")
            return False
    
    # Dry-run mode - simulate operation
    print(f"DRY-RUN: {operation_name} → {file_path}")
    
    # Fail mode - always fail
    if dry_run_fail_mode:
        print(f"DRY-RUN-FAIL: Simulating failure for {operation_name}")
        return False
    
    # Mixed mode - alternate between pass/fail
    if dry_run_mixed_mode:
        _DRY_RUN_MIX_COUNTER += 1
        should_fail = (_DRY_RUN_MIX_COUNTER % 2 == 0)
        if should_fail:
            print(f"DRY-RUN-MIXED: Simulating failure for {operation_name}")
            return False
        else:
            print(f"DRY-RUN-MIXED: Simulating success for {operation_name}")
    
    # Create placeholder if requested
    if dry_run_create_placeholders:
        try:
            # Create directory if needed
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            # Touch file to create empty placeholder
            Path(file_path).touch()
            print(f"DRY-RUN: Created placeholder → {file_path}")
        except Exception as e:
            print(f"DRY-RUN: Failed to create placeholder: {e}")
    
    return True

def dry_run_subprocess_call(operation_name, command, dry_run_mode=False, 
                            dry_run_fail_mode=False, dry_run_mixed_mode=False):
    """
    Wrapper for subprocess calls with dry-run support.
    
    Args:
        operation_name: Description of operation (e.g., "tesseract_convert")
        command: Command to execute (list or string)
        dry_run_mode: If True, skip actual execution
        dry_run_fail_mode: If True, simulate execution failure
        dry_run_mixed_mode: If True, alternate pass/fail
    
    Returns:
        subprocess.CompletedProcess or mock object
    """
    global _DRY_RUN_MIX_COUNTER
    
    # Normal mode - execute command
    if not dry_run_mode:
        return subprocess.run(command, capture_output=True, text=True)
    
    # Dry-run mode - simulate execution
    cmd_str = ' '.join(command) if isinstance(command, list) else command
    print(f"DRY-RUN: {operation_name} → {cmd_str}")
    
    # Create mock result object
    class MockResult:
        def __init__(self, returncode, stdout="", stderr=""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr
    
    # Fail mode - always fail
    if dry_run_fail_mode:
        print(f"DRY-RUN-FAIL: Simulating failure for {operation_name}")
        return MockResult(1, "", f"DRY-RUN simulated error for {operation_name}")
    
    # Mixed mode - alternate between pass/fail
    if dry_run_mixed_mode:
        _DRY_RUN_MIX_COUNTER += 1
        should_fail = (_DRY_RUN_MIX_COUNTER % 2 == 0)
        if should_fail:
            print(f"DRY-RUN-MIXED: Simulating failure for {operation_name}")
            return MockResult(1, "", f"DRY-RUN mixed mode simulated error")
        else:
            print(f"DRY-RUN-MIXED: Simulating success for {operation_name}")
    
    # Success - return mock success result
    return MockResult(0, f"DRY-RUN success for {operation_name}", "")

def dry_run_directory_operation(operation_name, dir_path, dry_run_mode=False,
                                dry_run_fail_mode=False, dry_run_mixed_mode=False):
    """
    Wrapper for directory operations with dry-run support.
    
    Args:
        operation_name: Description of operation (e.g., "create_dir", "remove_dir")
        dir_path: Path to directory
        dry_run_mode: If True, skip actual operation
        dry_run_fail_mode: If True, simulate operation failure
        dry_run_mixed_mode: If True, alternate pass/fail
    
    Returns:
        bool: True if operation succeeded (or would succeed), False otherwise
    """
    global _DRY_RUN_MIX_COUNTER
    
    # Normal mode - perform actual operation
    if not dry_run_mode:
        try:
            if "create" in operation_name.lower():
                os.makedirs(dir_path, exist_ok=True)
            elif "remove" in operation_name.lower():
                import shutil
                shutil.rmtree(dir_path, ignore_errors=True)
            return True
        except Exception as e:
            print(f"ERROR: {operation_name} failed: {e}")
            return False
    
    # Dry-run mode - simulate operation
    print(f"DRY-RUN: {operation_name} → {dir_path}")
    
    # Fail mode - always fail
    if dry_run_fail_mode:
        print(f"DRY-RUN-FAIL: Simulating failure for {operation_name}")
        return False
    
    # Mixed mode - alternate between pass/fail
    if dry_run_mixed_mode:
        _DRY_RUN_MIX_COUNTER += 1
        should_fail = (_DRY_RUN_MIX_COUNTER % 2 == 0)
        if should_fail:
            print(f"DRY-RUN-MIXED: Simulating failure for {operation_name}")
            return False
        else:
            print(f"DRY-RUN-MIXED: Simulating success for {operation_name}")
    
    return True

# end of dry-run helper functions

# ==================== Default modes ====================
def set_tqdm_mode(active):
    """Enable or disable global tqdm mode for all terminal output functions.

    This function controls whether terminal_user_xx functions use tqdm.write()
    or standard print() output. When tqdm mode is active, all terminal output
    will use tqdm.write() to avoid interference with progress bars.

    Args:
        active (bool): True to enable tqdm.write mode, False for normal print mode
    """
    global _TQDM_ACTIVE
    _TQDM_ACTIVE = active

def get_tqdm_mode():
    """Get current tqdm mode state.

    Returns:
        bool: True if tqdm mode is active, False otherwise
    """
    return _TQDM_ACTIVE

def indent_multiline(text, level=1):
    """
    Smart indentation function that applies consistent indentation to multi-line content.

    Args:
        text (str): The text content to indent (can be single or multi-line)
        level (int): Indentation level (1-4, maps to INDENT_L1-L4)

    Returns:
        str: Text with proper indentation applied to all lines

    Example:
        log_L1(file_logger.info, indent_multiline("Line 1\nLine 2\nLine 3"))
        # Results in:
        # "    Line 1\n    Line 2\n    Line 3"
    """
    # Mapping level to indent constants
    indent_map = {
        1: INDENT_L1,
        2: INDENT_L2,
        3: INDENT_L3,
        4: INDENT_L4
    }

    if level not in indent_map:
        level = 1  # Default to L1 if invalid level

    indent_str = indent_map[level]

    # Handle single line
    if '\n' not in text:
        return f"{indent_str}{text}"

    # Handle multi-line: apply indentation to each line
    lines = text.split('\n')
    indented_lines = []

    for line in lines:
        if line.strip():  # Only indent non-empty lines
            indented_lines.append(f"{indent_str}{line}")
        else:
            indented_lines.append("")  # Keep empty lines empty

    return '\n'.join(indented_lines)

def log_with_indent(logger_func, text, level=1, *args, **kwargs):
    """
    Convenience function to log with automatic multi-line indentation.

    Args:
        logger_func: The logger function (e.g., file_logger.info)
        text (str): The text to log (can contain format placeholders)
        level (int): Indentation level (1-4)
        *args: Arguments for string formatting
        **kwargs: Keyword arguments for logger function

    Example:
        log_with_indent(file_logger.info, "CONFIG_DATA:\nLine 1\nLine 2")
        # Automatically applies L2 indentation to all lines
    """
    # Apply formatting if args provided
    if args:
        formatted_text = text % args
    else:
        formatted_text = text

    # Apply indentation
    indented_text = indent_multiline(formatted_text, level)

    # Call the logger function
    logger_func(indented_text, **kwargs)

def log_L1(logger_func, text, *args, **kwargs):
    """Log with L1 indentation."""
    return log_with_indent(logger_func, text, 1, *args, **kwargs)

def log_L2(logger_func, text, *args, **kwargs):
    """Log with L2 indentation."""
    return log_with_indent(logger_func, text, 2, *args, **kwargs)

def log_L3(logger_func, text, *args, **kwargs):
    """Log with L3 indentation."""
    return log_with_indent(logger_func, text, 3, *args, **kwargs)

def log_L4(logger_func, text, *args, **kwargs):
    """Log with L4 indentation."""
    return log_with_indent(logger_func, text, 4, *args, **kwargs)

def now_utc() -> "datetime.datetime":
    """Return a timezone-aware datetime object in Vancouver, BC timezone (America/Vancouver).
    
    Automatically handles daylight savings:
    - PDT (Pacific Daylight Time): UTC-7 (March-November)
    - PST (Pacific Standard Time): UTC-8 (November-March)
    """
    try:
        vancouver_tz = zoneinfo.ZoneInfo("America/Vancouver")
        return datetime.datetime.now(vancouver_tz)
    except Exception:
        # Fallback to UTC-8 (PST) if zoneinfo unavailable
        utc_minus_8 = datetime.timezone(datetime.timedelta(hours=-8))
        return datetime.datetime.now(utc_minus_8)

def now_utc_iso() -> str:
    """Return current Vancouver, BC time as ISO8601 string with milliseconds and timezone offset."""
    return now_utc().isoformat(timespec='milliseconds')

def notice(self, message, *args, **kwargs):
    """Log a message with severity 'NOTICE' (between INFO and WARNING)."""
    if self.isEnabledFor(NOTICE_LEVEL):
        self._log(NOTICE_LEVEL, message, args, **kwargs)


# Add notice() method to Logger class
logging.Logger.notice = notice
NOTICE_LEVEL = 25
logging.addLevelName(NOTICE_LEVEL, "NOTICE")

def format_time(seconds):
    """Format seconds as XhXXmXXs."""
    if seconds is None or seconds < 0:
        return "0h00m00s"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}h{m:02d}m{s:02d}s"

# end of default modes & logging indentation functions

# ====================  SYSTEM RESOURCES & UTILITY FUNCTIONS ====================

def get_system_resources():
    """
    Detect system hardware resources with modern baseline assumptions.

    Returns:
        dict: System resource information including:
            - memory_gb: Total system RAM in GB
            - cpu_cores: Number of CPU cores (physical + logical)
            - physical_cores: Physical CPU cores only
            - available_memory_gb: Available RAM for training (75% of total)
            - system_class: Classification (tier1, tier2, tier3, tier4, tier5)
            - detection_method: How values were determined

    Note:
        Updated for modern hardware (2025+):
        - Uses 75% of total RAM as available for training
        - Better CPU detection with logical/physical core differentiation
        - Graceful fallback to conservative estimates if psutil unavailable
    """
    # Check if psutil is available
    if not PSUTIL_AVAILABLE or psutil is None:
        # Fallback for systems without psutil - use conservative modern estimates
        return {
            'memory_gb': 16.0,  # Conservative modern estimate
            'cpu_cores': 8,     # Conservative modern estimate
            'physical_cores': 4, # Conservative estimate for physical cores
            'available_memory_gb': 12.0,  # 75% of estimated RAM
            'system_class': 'tier2',   # Conservative but reasonable default
            'detection_method': 'fallback_no_psutil',
            'memory_utilization': None
        }

    try:
        # Use psutil for accurate hardware detection
        # Memory detection
        memory_info = psutil.virtual_memory()
        total_memory_gb = round(memory_info.total / (1024**3), 1)
        available_memory_gb = round(total_memory_gb * 0.75, 1)  # Reserve 25% for system

        # CPU detection with fallbacks
        cpu_cores = psutil.cpu_count(logical=True) or 4  # Includes hyperthreading
        physical_cores = psutil.cpu_count(logical=False) or 2  # Physical cores only

        # System classification based on modern standards
        if total_memory_gb >= 64 and cpu_cores >= 12:
            system_class = "tier5"
        elif total_memory_gb >= 32 and cpu_cores >= 8:
            system_class = "tier4"
        elif total_memory_gb >= 16 and cpu_cores >= 6:
            system_class = "tier3"
        elif total_memory_gb >= 8 and cpu_cores >= 4:
            system_class = "tier2"
        else:
            system_class = "tier1"

        return {
            'memory_gb': total_memory_gb,
            'cpu_cores': cpu_cores,
            'physical_cores': physical_cores,
            'available_memory_gb': available_memory_gb,
            'system_class': system_class,
            'detection_method': 'psutil',
            'memory_utilization': round(memory_info.percent, 1)
        }

    except (AttributeError, Exception) as e:
        # Fallback if psutil exists but fails - use conservative modern estimates
        return {
            'memory_gb': 16.0,  # Conservative modern estimate
            'cpu_cores': 8,     # Conservative modern estimate
            'physical_cores': 4, # Conservative estimate for physical cores
            'available_memory_gb': 12.0,  # 75% of estimated RAM
            'system_class': 'tier2',   # Conservative but reasonable default
            'detection_method': f'fallback_error_{type(e).__name__}',
            'memory_utilization': None
        }

def _get_upgrade_recommendations(memory_gb, cpu_cores):
    """
    Determine which config tiers the system can handle based on hardware specs.

    Args:
        memory_gb: Total system memory in GB
        cpu_cores: Total CPU cores (logical)

    Returns:
        list: Config tiers the system can handle (e.g., ['tier1', 'tier2', 'tier3'])
    """
    recommendations = []

    for config_name in ['tier1', 'tier2', 'tier3', 'tier4', 'tier5']:
        config = NETWORK_CONFIGS[config_name]

        # Check if system meets minimum requirements
        min_memory = config.get('min_memory_gb', 4)
        min_cores = config.get('min_cpu_cores', MIN_CPU_CORES_DEFAULT)

        if memory_gb >= min_memory and cpu_cores >= min_cores:
            recommendations.append(config_name)

    return recommendations

def select_optimal_network_config(system_resources=None, preference=None, img_height=0):
    """
    Select network configuration based on system capabilities.

    Args:
        system_resources: Dict from get_system_resources(), if None will auto-detect
                         If int is passed (legacy char_count), will be ignored and auto-detect
        preference: Optional config name override ('tier1', 'tier2', etc.)
        img_height: Image height for network spec template formatting (default: 0 for dynamic)

    Returns:
        tuple: (net_spec, config_name, description) for main script compatibility
    """
    # Handle legacy calling with char_count as first parameter
    if isinstance(system_resources, int):
        system_resources = None

    # Auto-detect resources if not provided
    if system_resources is None:
        system_resources = get_system_resources()

    # Handle direct preference override
    if preference and preference in NETWORK_CONFIGS:
        config = NETWORK_CONFIGS[preference]
        net_spec = config['template']
        description = f"{preference.capitalize()} Network ({config['description']})"
        return net_spec, preference, description

    # Use system classification with upgrade bias
    available_configs = system_resources.get('recommendations', {}).get('can_upgrade_to', [])

    if available_configs:
        # Pick highest quality config system can handle
        for config_name in ['tier5', 'tier4', 'tier3', 'tier2', 'tier1']:
            if config_name in available_configs:
                selected_config = config_name
                break
        else:
            # Fallback to system class
            selected_config = system_resources.get('system_class', 'tier1')
    else:
        # Use system class or conservative fallback
        selected_config = system_resources.get('system_class', 'tier1')

    # Return tuple format for main script compatibility
    config = NETWORK_CONFIGS[selected_config]
    net_spec = config['template']
    description = f"{selected_config.capitalize()} Network ({config['description']})"

    return net_spec, selected_config, description

def populate_version_dependent_paths(version_string, log_file_name, script_name):
    """
    Populate version-dependent file paths with AUTHORITATIVE version data from main script.

    This function enforces that the main script is the single source of truth for all
    version information. NO fallback logic is provided - version data must be explicitly
    provided by the main script.

    Args:
        version_string (str): AUTHORITATIVE version string from main script (e.g., "v30.8.3")
        log_file_name (str): AUTHORITATIVE log file name from main script
        script_name (str): AUTHORITATIVE script name from main script

    Returns:
        dict: Populated file paths using authoritative version data

    Raises:
        ValueError: If any version parameter is None or empty (no fallback allowed)
    """
    if not version_string or not log_file_name or not script_name:
        raise ValueError(
            "All version parameters are required and must be non-empty. "
            "No fallback logic provided - main script must supply authoritative version data."
        )

    global LOG_FILE, PRINT_TERMINAL_TO_LOG_FILE, iteration_log_file, VERSION_STRING

    # Store the authoritative version string globally
    VERSION_STRING = version_string

    LOG_FILE = os.path.join(BASE_DIR, log_file_name)
    PRINT_TERMINAL_TO_LOG_FILE = os.path.join(BASE_DIR, f"log_terminal_ipa_{version_string.replace('.', '_')}.log")
    iteration_log_file = os.path.join(BASE_DIR, f"log_iterations_{version_string.replace('.', '_')}.log")

    return {
        "LOG_FILE": LOG_FILE,
        "PRINT_TERMINAL_TO_LOG_FILE": PRINT_TERMINAL_TO_LOG_FILE,
        "iteration_log_file": iteration_log_file,
        "version_source": "AUTHORITATIVE_FROM_MAIN_SCRIPT"
    }

def _validate_parameter(section_name, param_name, value, rules):
    """Helper function to validate a single parameter against rules."""
    param_issues = []
    rule = rules.get(param_name)

    if not rule:
        return param_issues  # No validation rule defined

    # Type validation
    expected_type = rule["type"]
    if not isinstance(value, expected_type):
        if isinstance(expected_type, tuple):
            type_names = " or ".join([t.__name__ for t in expected_type])
        else:
            type_names = expected_type.__name__
        param_issues.append(f"{section_name}.{param_name} must be a {type_names}, got {type(value).__name__}")
        return param_issues  # Skip further validation if type is wrong

    # Range validation
    if "min" in rule:
        min_val = rule["min"]
        exclusive = rule.get("exclusive", False)
        if exclusive and value <= min_val:
            param_issues.append(f"{section_name}.{param_name} must be greater than {min_val}")
        elif not exclusive and value < min_val:
            param_issues.append(f"{section_name}.{param_name} must be >= {min_val}")

    if "max" in rule:
        max_val = rule["max"]
        exclusive = rule.get("exclusive", False)
        if exclusive and value >= max_val:
            param_issues.append(f"{section_name}.{param_name} must be less than {max_val}")
        elif not exclusive and value > max_val:
            param_issues.append(f"{section_name}.{param_name} must be <= {max_val}")

    return param_issues

def _validate_section(config_section, section_name, validation_rules):
    """Helper function to validate an entire config section."""
    section_issues = []
    if section_name in config_section and isinstance(config_section[section_name], dict):
        section_data = config_section[section_name]
        for param_name, value in section_data.items():
            if param_name != "use_defaults":  # Skip meta-flags
                section_issues.extend(_validate_parameter(section_name, param_name, value, validation_rules))
    return section_issues

def _check_use_defaults_recursive(data, path="", issues=None):
    """Recursively check use_defaults flags throughout the config."""
    if issues is None:
        issues = []

    use_defaults_sections = []

    if isinstance(data, dict):
        for key, value in data.items():
            current_path = f"{path}.{key}" if path else key
            if key == "use_defaults":
                if not isinstance(value, bool):
                    issues.append(f"{current_path} must be true or false")
                else:
                    use_defaults_sections.append((current_path, value))
            elif isinstance(value, dict):
                nested_sections = _check_use_defaults_recursive(value, current_path, issues)
                use_defaults_sections.extend(nested_sections)

    return use_defaults_sections

def validate_config_content_comprehensive(config_data):
    """
    Comprehensive content validation for config values using data-driven validation rules.

    This function validates that all config values are legitimate and will be
    accepted by the training pipeline. It checks:
    - Training parameter ranges and types (including new early stopping parameters)
    - Image generation parameters for validity
    - Network specification string format
    - Performance environment variable values
    - Dependencies and timeouts
    - Font preference validation
    - use_defaults flag consistency
    - Hierarchical config structure (custom/defaults sections)

    Args:
        config_data (dict): Loaded configuration data

    Returns:
        list: List of content validation issues found
    """
    issues = []

    # Define validation rules for maintainability
    training_validation_rules = {
        # Basic training parameters
        "max_iterations": {"type": int, "min": 1, "max": 1000000},
        "learning_rate": {"type": (int, float), "min": 0.00001, "max": 1.0},
        "target_error_rate": {"type": (int, float), "min": 0.0001, "max": 0.5},
        "debug_interval": {"type": int, "min": 0, "max": 10000},
        "debug_interval_diagnostics": {"type": int, "min": 1, "max": 1000},
        "ratio_train": {"type": (int, float), "min": 0.1, "max": 0.99},
        "max_image_mb": {"type": int, "min": 100, "max": 500000},

        # Advanced training parameters
        "momentum": {"type": (int, float), "min": 0.0, "max": 1.0},
        "adam_beta": {"type": (int, float), "min": 0.0, "max": 1.0, "exclusive": True},
        "adam_beta1": {"type": (int, float), "min": 0.0, "max": 1.0, "exclusive": True},
        "adam_beta2": {"type": (int, float), "min": 0.0, "max": 1.0, "exclusive": True},
        "weight_range": {"type": (int, float), "min": 0.001, "max": 10.0},
        "net_mode": {"type": int, "min": 1, "max": 1000},
        "stability_test_renders": {"type": int, "min": 1, "max": 1000},
        "consensus_threshold": {"type": (int, float), "min": 0.1, "max": 1.0},
        "training_completion_threshold": {"type": (int, float), "min": 0.5, "max": 1.0},
        "model_selection_delay": {"type": (int, float), "min": 0.0, "max": 60.0},
        "accuracy_decimal_places": {"type": int, "min": 0, "max": 10},

        # New early stopping and diagnostic parameters
        "diagnostic_iterations": {"type": int, "min": 1, "max": 10000},
        "early_stopping_patience": {"type": int, "min": 1, "max": 100000},
        "perfect_bcer_threshold": {"type": int, "min": 1, "max": 1000},
        "memorization_threshold": {"type": int, "min": 1, "max": 1000},
        "overfitting_bcer_limit": {"type": (int, float), "min": 0.0001, "max": 0.1},
        "rms_stagnation_variance": {"type": (int, float), "min": 0.00001, "max": 1.0}
    }

    image_validation_rules = {
        "dpi": {"type": int, "min": 72, "max": 2400},
        "font_size": {"type": int, "min": 8, "max": 1000},
        "cell_padding": {"type": int, "min": 0, "max": 500},
        "chars_per_line": {"type": int, "min": 1, "max": 100},
        "padding_x": {"type": int, "min": 0, "max": 2000},
        "padding_y": {"type": int, "min": 0, "max": 2000},
        "image_height": {"type": int, "min": 36, "max": 5000}  # Dynamically calculated, but validated if present
    }

    dependency_validation_rules = {
        "package_install_timeout": {"type": int, "min": 10, "max": 3600},
        "system_install_timeout": {"type": int, "min": 60, "max": 7200},
        "git_operation_timeout": {"type": int, "min": 30, "max": 3600},
        "java_validation_timeout": {"type": int, "min": 1, "max": 300},
        "java_check_timeout": {"type": int, "min": 1, "max": 60}
    }

    # Handle both hierarchical (custom/defaults) and legacy flat structure
    sections_to_validate = []

    if "custom" in config_data and isinstance(config_data["custom"], dict):
        # New hierarchical structure - validate custom section
        sections_to_validate.append(("custom", config_data["custom"]))

    if "defaults" in config_data and isinstance(config_data["defaults"], dict):
        # Also validate defaults section for completeness
        sections_to_validate.append(("defaults", config_data["defaults"]))

    if not sections_to_validate:
        # Legacy flat structure
        sections_to_validate.append(("", config_data))

    # Validate all sections
    for section_prefix, section_data in sections_to_validate:
        prefix = f"{section_prefix}." if section_prefix else ""

        # Validate training parameters
        issues.extend(_validate_section(section_data, f"{prefix}training", training_validation_rules))

        # Validate image parameters
        issues.extend(_validate_section(section_data, f"{prefix}image", image_validation_rules))

        # Validate dependency parameters
        issues.extend(_validate_section(section_data, f"{prefix}dependencies", dependency_validation_rules))

        # Validate network specification if custom
        if "network" in section_data and isinstance(section_data["network"], dict):
            network = section_data["network"]

            if "architecture" in network:
                arch = network["architecture"]
                if not isinstance(arch, str):
                    issues.append(f"{prefix}network.architecture must be a string")
                elif arch not in NETWORK_CONFIGS:
                    issues.append(f"{prefix}network.architecture must be one of: {list(NETWORK_CONFIGS.keys())}")

            if "custom_spec" in network and network["custom_spec"] is not None:
                spec = network["custom_spec"]
                if isinstance(spec, str) and spec.strip():
                    # Enhanced network spec format validation
                    if not (spec.startswith("[") and spec.endswith("]")):
                        issues.append(f"{prefix}network.custom_spec must be enclosed in square brackets")
                    elif "O1c" not in spec:
                        issues.append(f"{prefix}network.custom_spec must contain output layer specification (O1c)")
                    elif not any(layer in spec for layer in ["Lfy", "Lfx", "Lrx"]):
                        issues.append(f"{prefix}network.custom_spec must contain LSTM layers (Lfy, Lfx, or Lrx)")
                elif not isinstance(spec, str):
                    issues.append(f"{prefix}network.custom_spec must be a string or null")

        # Validate performance environment variables
        if "performance" in section_data and isinstance(section_data["performance"], dict):
            perf = section_data["performance"]
            if "environment" in perf and isinstance(perf["environment"], dict):
                env = perf["environment"]

                thread_vars = ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]
                for thread_var in thread_vars:
                    if thread_var in env:
                        try:
                            threads = int(env[thread_var])
                            if not (1 <= threads <= 128):  # Increased max for modern systems
                                issues.append(f"{prefix}performance.environment.{thread_var} must be between 1 and 128")
                        except (ValueError, TypeError):
                            issues.append(f"{prefix}performance.environment.{thread_var} must be a valid integer")

        # Validate font preference order
        if "fonts" in section_data and isinstance(section_data["fonts"], dict):
            fonts_section = section_data["fonts"]
            if "preference_order" in fonts_section:
                fonts = fonts_section["preference_order"]
                if not isinstance(fonts, list):
                    issues.append(f"{prefix}fonts.preference_order must be a list")
                elif len(fonts) == 0:
                    issues.append(f"{prefix}fonts.preference_order must not be empty")
                else:
                    # Validate each font name is a string
                    for i, font in enumerate(fonts):
                        if not isinstance(font, str):
                            issues.append(f"{prefix}fonts.preference_order[{i}] must be a string")
                        elif not font.strip():
                            issues.append(f"{prefix}fonts.preference_order[{i}] must not be empty")

        # Validate paths section
        if "paths" in section_data and isinstance(section_data["paths"], dict):
            paths_section = section_data["paths"]
            required_path_keys = ["tessdata_dir", "output_dir", "fonts_dir", "cache_dir", "base_traineddata"]
            for path_key in required_path_keys:
                if path_key in paths_section:
                    path_value = paths_section[path_key]
                    if not isinstance(path_value, str):
                        issues.append(f"{prefix}paths.{path_key} must be a string")
                    elif not path_value.strip():
                        issues.append(f"{prefix}paths.{path_key} must not be empty")

        # Validate logging section
        if "logging" in section_data and isinstance(section_data["logging"], dict):
            logging_section = section_data["logging"]

            if "max_run_log_files" in logging_section:
                max_files = logging_section["max_run_log_files"]
                if not isinstance(max_files, int) or max_files < 1:
                    issues.append(f"{prefix}logging.max_run_log_files must be a positive integer")

            if "master_log_size_threshold_mb" in logging_section:
                threshold = logging_section["master_log_size_threshold_mb"]
                if not isinstance(threshold, (int, float)) or threshold < 1:
                    issues.append(f"{prefix}logging.master_log_size_threshold_mb must be a positive number")

    # Validate use_defaults flag consistency across all sections
    use_defaults_sections = _check_use_defaults_recursive(config_data, "", issues)

    # Validate system section
    if "system" in config_data and isinstance(config_data["system"], dict):
        system = config_data["system"]
        if "use_defaults" in system:
            if not isinstance(system["use_defaults"], bool):
                issues.append("system.use_defaults must be true or false")

    # Report on use_defaults flags found for transparency
    if use_defaults_sections:
        active_defaults = [path for path, value in use_defaults_sections if value is True]
        if active_defaults:
            # This is informational, not an error - helps users understand config behavior
            issues.append(f"INFO: The following sections have use_defaults=true and will ignore custom values: {', '.join(active_defaults)}")

    return issues

# end of system resources and utility functions

# ====================  FONT CONFIGURATION ====================
# Font preference order and prioritization functions

# COMMENTED OUT FOR DEV STAGE - Future implementation when multi-font training is needed
# Currently FONTS is populated by simple directory scan in tesseract_ipa_logging.py
"""
def create_specialized_font_prioritization():
    '''Create FONTS list with character-type specialized font prioritization.

    Two-tier strategy:
    1. Diacritic-optimized fonts first (LibertinusSerif, DejaVu Serif, DejaVu Sans)
    2. Base character-optimized fonts (NotoSans variants, Libertinus fonts, Everson Mono, DejaVu fonts)

    This prevents both diacritic fallbacks and base character exclusions by using
    fonts that excel at specific character types in optimal order.
    '''
    # Build final specialized list: Diacritic fonts first, base char fonts second, others last
    return diacritic_fonts + base_char_fonts + other_fonts
"""

# end of font prioritization planning - not currently implemented or in use

# ==================== CONFIG FILE OPERATIONS ====================
# File creation and management (depends on Section 9)

def default_config(log_file_name=None, script_name=None):
    """
    Generate a complete ipa-config.yaml template with AUTHORITATIVE version data.

    This function creates a comprehensive configuration template that includes:
    - All mode flags with descriptions
    - Training parameters with defaults
    - Network architecture options
    - Performance tuning settings
    - Environment variable overrides

    Args:
        log_file_name (str, optional): AUTHORITATIVE log file name from main script
        script_name (str, optional): AUTHORITATIVE script name from main script

    Returns:
        dict: Complete configuration structure with authoritative version data

    Note:
        If version parameters are not provided, generic placeholders are used.
        For production config generation, always provide authoritative version data.
    """
    # Use authoritative version data if provided, otherwise use placeholder
    actual_log_file = log_file_name if log_file_name else "ipa_training_PLACEHOLDER.log"

    template_dict = {
        "system": {
            "use_defaults": False  # Set to true to ignore all custom settings and use defaults
        },

        # ==================== DEFAULT SETTINGS (REFERENCE) ====================
        "defaults": {
            "modes": {
                "verbose": VERBOSE_MODE,
                "debug": DEBUG_MODE,
                "print_logging": PRINT_MODE,
                "reset": RESET_MODE,
                "prompt": False
            },
            "training": {
                "max_iterations": MAX_ITERATIONS_DEFAULT,
                "learning_rate": LEARNING_RATE_DEFAULT,
                "target_error_rate": TARGET_ERROR_RATE_DEFAULT,
                "debug_interval": DEBUG_INTERVAL_DEFAULT,
                "debug_interval_diagnostics": DEBUG_INTERVAL_DIAGNOSTICS_DEFAULT,
                "ratio_train": RATIO_TRAIN_DEFAULT,
                "max_image_mb": MAX_IMAGE_MB_DEFAULT,
                "momentum": MOMENTUM_DEFAULT,
                "adam_beta": ADAM_BETA_DEFAULT,
                "adam_beta1": ADAM_BETA1_DEFAULT,
                "adam_beta2": ADAM_BETA2_DEFAULT,
                "weight_range": WEIGHT_RANGE_DEFAULT,
                "net_mode": NET_MODE_DEFAULT,
                "stability_test_renders": STABILITY_TEST_RENDERS_DEFAULT,
                "consensus_threshold": CONSENSUS_THRESHOLD_DEFAULT,
                "training_completion_threshold": TRAINING_COMPLETION_THRESHOLD,
                "model_selection_delay": MODEL_SELECTION_DELAY,
                "accuracy_decimal_places": ACCURACY_DECIMAL_PLACES,
                "diagnostic_iterations": DIAGNOSTIC_ITERATIONS,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                "perfect_bcer_threshold": PERFECT_BCER_THRESHOLD,
                "memorization_threshold": MEMORIZATION_THRESHOLD,
                "overfitting_bcer_limit": OVERFITTING_BCER_LIMIT,
                "rms_stagnation_variance": RMS_STAGNATION_VARIANCE
            },
            "network": {
                "architecture": NETWORK_ARCHITECTURE_DEFAULT,
                "custom_spec": None,  # Set to None to use tier architecture, or provide custom spec
                "available_configs": NETWORK_CONFIGS
            },
            "performance": {
                "environment": PERFORMANCE_ENV_DEFAULTS
            },
            "fonts": {
                "preference_order": FONT_PREFERENCE_DEFAULT
            },
            "image": {
                "dpi": IMG_DPI_DEFAULT,
                "font_size": FONT_SIZE_DEFAULT,
                "cell_padding": CELL_PADDING_DEFAULT,
                "chars_per_line": CHARS_PER_LINE_DEFAULT,
                "padding_x": PADDING_X_DEFAULT,
                "padding_y": PADDING_Y_DEFAULT,
                "image_height": IMAGE_HEIGHT_DEFAULT
            },
            "paths": {
                "tessdata_dir": TESSDATA_DIR,
                "output_dir": OUTPUT_DIR,
                "fonts_dir": FONTS_DIR,
                "cache_dir": CACHE_DIR,
                "base_traineddata": BASE_TRAINEDDATA,
            },
            "logging": {
                "log_file": actual_log_file,
                "max_run_log_files": MAX_RUN_LOG_FILES,
                "master_log_size_threshold_mb": MASTER_LOG_SIZE_THRESHOLD // (1024 * 1024)
            },
            "dependencies": {
                "package_install_timeout": PACKAGE_INSTALL_TIMEOUT_DEFAULT,
                "system_install_timeout": SYSTEM_INSTALL_TIMEOUT_DEFAULT,
                "git_operation_timeout": GIT_OPERATION_TIMEOUT_DEFAULT,
                "java_validation_timeout": JAVA_VALIDATION_TIMEOUT_DEFAULT,
                "java_check_timeout": JAVA_CHECK_TIMEOUT_DEFAULT,
                "tessdata_search_paths": TESSDATA_SEARCH_PATHS_DEFAULT,
                "tessdata_best_search_paths": TESSDATA_BEST_SEARCH_PATHS_DEFAULT,
                "java8_search_paths": JAVA8_SEARCH_PATHS_DEFAULT,
                "langdata_repo_url": LANGDATA_REPO_URL_DEFAULT,
                "tessdata_repo_url": TESSDATA_REPO_URL_DEFAULT,
                "supported_font_extensions": SUPPORTED_FONT_EXTENSIONS_DEFAULT,
                "required_project_dirs": REQUIRED_PROJECT_DIRS_DEFAULT,
                "critical_ipa_files": CRITICAL_IPA_FILES_DEFAULT,
                "tessdata_config_files": TESSDATA_CONFIG_FILES_DEFAULT,
                "tessdata_model_files": TESSDATA_MODEL_FILES_DEFAULT,
                "required_langdata_files": REQUIRED_LANGDATA_FILES_DEFAULT,
                "scrollview_jar_signatures": SCROLLVIEW_JAR_SIGNATURES_DEFAULT,
                "required_java_version": REQUIRED_JAVA_VERSION_DEFAULT,
                "inventory_module_name": INVENTORY_MODULE_NAME_DEFAULT,
                "java_package_names": JAVA_PACKAGE_NAMES_DEFAULT,
                "required_python_packages": REQUIRED_PYTHON_PACKAGES_DEFAULT,
                "tesseract_command_alternatives": TESSERACT_COMMAND_ALTERNATIVES_DEFAULT,
                "text_2_image_command_alternatives": TEXT_2_IMAGE_COMMAND_ALTERNATIVES_DEFAULT,
                "combine_tessdata_command_alternatives": COMBINE_TESSDATA_COMMAND_ALTERNATIVES_DEFAULT,
                "lstmtraining_command_alternatives": LSTMTRAINING_COMMAND_ALTERNATIVES_DEFAULT,
                "unicharset_extractor_command_alternatives": UNICHARSET_EXTRACTOR_COMMAND_ALTERNATIVES_DEFAULT,
                "wordlist_2_dawg_command_alternatives": WORDLIST_2_DAWG_COMMAND_ALTERNATIVES_DEFAULT,
                "dawg_2_wordlist_command_alternatives": DAWG_2_WORDLIST_COMMAND_ALTERNATIVES_DEFAULT,
                "mftraining_command_alternatives": MFTRAINING_COMMAND_ALTERNATIVES_DEFAULT,
                "cntraining_command_alternatives": CNTRAINING_COMMAND_ALTERNATIVES_DEFAULT,
                "shapeclustering_command_alternatives": SHAPECLUSTERING_COMMAND_ALTERNATIVES_DEFAULT
            },
            "scrollview_state": SCROLLVIEW_STATE
        },

        # ==================== CUSTOM SETTINGS (USER OVERRIDES) ====================
        "custom": None  # Will be set to copy of defaults below for initial template
    }

    # Create custom section as copy of defaults for initial template
    # Users can then modify custom values without affecting defaults
    template_dict["custom"] = {
        section_name: section_data.copy() if isinstance(section_data, dict) else section_data
        for section_name, section_data in template_dict["defaults"].items()
    }

    return template_dict

def validate_config_health(config_path=None):
    """
    Validate configuration file health and completeness.

    This function performs comprehensive config validation including:
    - File existence and readability
    - YAML syntax validation
    - Required section completeness
    - Value type and range validation
    - Network architecture validation

    Args:
        config_path (str, optional): Path to config file. Defaults to CONFIG_FILE_PATH.

    Returns:
        tuple: (is_healthy: bool, issues: list, config_data: dict)
    """
    if config_path is None:
        config_path = CONFIG_FILE_PATH

    issues = []
    config_data = {}

    # Check file existence
    if not os.path.exists(config_path):
        issues.append(f"Config file does not exist: {config_path}")
        return False, issues, {}

    # Check file readability
    try:
        if not YAML_AVAILABLE or yaml is None:
            issues.append("PyYAML not available - cannot validate config file")
            return False, issues, {}

        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
    except PermissionError:
        issues.append(f"Config file not readable: {config_path}")
        return False, issues, {}
    except Exception as e:
        # Handle both yaml.YAMLError and other exceptions
        if YAML_AVAILABLE and yaml is not None and hasattr(yaml, 'YAMLError') and isinstance(e, yaml.YAMLError):
            issues.append(f"YAML syntax error in config: {e}")
        else:
            issues.append(f"Error loading config file: {e}")
        return False, issues, {}

    # Validate config completeness
    template = default_config()

    # Check required sections - support both new structured and legacy formats
    has_new_format = "defaults" in config_data and "custom" in config_data
    has_legacy_format = any(section in config_data for section in ["modes", "training", "network"])

    if has_new_format:
        # Validate new structured format
        for parent_section in ["defaults", "custom"]:
            if parent_section in config_data:
                parent_data = config_data[parent_section]
                if not isinstance(parent_data, dict):
                    issues.append(f"Config section '{parent_section}' must be a dictionary")
                else:
                    # Check Level 2 completeness: subsections (modes, training, network, etc.)
                    if parent_section in template and isinstance(template[parent_section], dict):
                        template_sections = set(template[parent_section].keys())
                        config_sections = set(parent_data.keys())
                        missing_sections = template_sections - config_sections
                        if missing_sections:
                            issues.append(f"Config '{parent_section}' is missing sections: {', '.join(sorted(missing_sections))}")

                    # Check Level 3 completeness: individual parameters within each subsection
                    for section_name in ["modes", "training", "network", "image", "paths", "logging", "dependencies", "performance", "fonts", "scrollview_state"]:
                        if section_name in parent_data:
                            if not isinstance(parent_data[section_name], dict):
                                issues.append(f"Config section '{parent_section}.{section_name}' must be a dictionary")
                            elif parent_section in template and section_name in template[parent_section]:
                                # Check for missing parameters within this subsection
                                template_params = set(template[parent_section][section_name].keys()) if isinstance(template[parent_section][section_name], dict) else set()
                                config_params = set(parent_data[section_name].keys()) if isinstance(parent_data[section_name], dict) else set()
                                missing_params = template_params - config_params
                                if missing_params and len(missing_params) <= 5:  # Only report if reasonably small number missing
                                    issues.append(f"Config '{parent_section}.{section_name}' is missing parameters: {', '.join(sorted(missing_params))}")
                                elif missing_params:
                                    issues.append(f"Config '{parent_section}.{section_name}' is missing {len(missing_params)} parameters")
    elif has_legacy_format:
        # Validate legacy format for backward compatibility
        for section_name in ["modes", "training", "network"]:
            if section_name not in config_data:
                issues.append(f"Missing required config section: {section_name}")
            elif not isinstance(config_data[section_name], dict):
                issues.append(f"Config section '{section_name}' must be a dictionary")
    else:
        issues.append("Config file must contain either new format (defaults/custom sections) or legacy format (direct sections)")

    # Validate training parameters
    if "training" in config_data:
        training = config_data["training"]

        # Check numeric ranges
        if "max_iterations" in training:
            if not isinstance(training["max_iterations"], int) or training["max_iterations"] < 1:
                issues.append("training.max_iterations must be a positive integer")

        if "learning_rate" in training:
            if not isinstance(training["learning_rate"], (int, float)) or training["learning_rate"] <= 0:
                issues.append("training.learning_rate must be a positive number")

        if "ratio_train" in training:
            ratio = training["ratio_train"]
            if not isinstance(ratio, (int, float)) or not (0 < ratio < 1):
                issues.append("training.ratio_train must be a number between 0 and 1")

    # Validate network configuration
    if "network" in config_data:
        network = config_data["network"]

        if "architecture" in network:
            arch = network["architecture"]
            if arch not in NETWORK_CONFIGS:
                issues.append(f"Unknown network architecture: {arch}. Available: {list(NETWORK_CONFIGS.keys())}")

    # Enhanced content verification - validate that values will work in training pipeline
    content_issues = validate_config_content_comprehensive(config_data)
    issues.extend(content_issues)

    is_healthy = len(issues) == 0
    return is_healthy, issues, config_data

def generate_config_yaml_content(template, script_name=None):
    """Generate YAML config content from template dictionary."""
    # Create header with script info
    header_script_name = script_name if script_name else "Tesseract IPA Training Pipeline [VERSION_PLACEHOLDER]"

    # Build config structure with custom first, defaults second
    config_structure = {
        'system': {'use_defaults': False},
        'custom': template['custom'],
        'defaults': template['defaults']
    }

    # Load header template from file
    header_template_path = os.path.join(BASE_DIR, "config_yaml_header_template.txt")
    with open(header_template_path, 'r', encoding='utf-8') as f:
        header_template = f.read()
       # Format the template with script name
    yaml_content = header_template.format(header_script_name=header_script_name)

    # Add the actual YAML structure with 160 character line width to prevent template wrapping
    yaml_content += yaml.dump(config_structure, default_flow_style=False, sort_keys=False, indent=2, width=160)

    return yaml_content

def ensure_config_exists(config_path=None, log_file_name=None, script_name=None):
    """
    Ensure configuration file exists, creating from template with AUTHORITATIVE version data.

    This is a refactored version that separates template generation from file management.
    Validates existing config file health and creates a new comprehensive YAML configuration
    file from template if needed. Uses generate_config_yaml_content() for template generation.

    Args:
        config_path (str, optional): Path to config file. Defaults to CONFIG_FILE_PATH.
        log_file_name (str, optional): AUTHORITATIVE log file name from main script
        script_name (str, optional): AUTHORITATIVE script name from main script

    Returns:
        tuple: (created: bool, config_path: str, issues: list)
            - created: True if new config was created, False if existing was healthy
            - config_path: Path to the config file
            - issues: List of any problems encountered during creation

    Note:
        For production use, always provide authoritative version data to ensure
        accurate config file generation without placeholder values. Requires PyYAML.

        This separated version improves modularity by extracting template generation
        into generate_config_yaml_content() for better testing and reusability.
    """
    if config_path is None:
        config_path = CONFIG_FILE_PATH

    # Check if config already exists and is healthy
    is_healthy, issues, _ = validate_config_health(config_path)

    if is_healthy:
        return False, config_path, []

    # Generate config file with separated template generation
    try:
        if not YAML_AVAILABLE or yaml is None:
            return False, config_path, ["PyYAML not available - cannot create config file"]

        # Step 1: Generate template data (existing function)
        template = default_config(log_file_name, script_name)

        # Step 2: Generate YAML content (new separated function)
        yaml_content = generate_config_yaml_content(template, script_name)

        # Step 3: Write config file
        with open(config_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)

        return True, config_path, []

    except Exception as e:
        return False, config_path, [f"Failed to create config file: {e}"]

# ==================== CONFIG SYSTEM CORE ====================
# Core config system functions

def initialize_config_system(log_file_name=None, script_name=None):
    """
    Initialize and validate the entire config system with complete fallback hierarchy.

    This function implements the intended config loading logic:
    1. Check if config file exists
    2. If no config file -> create new config file
    3. If config exists -> validate health
    4. If healthy -> load and return config data
    5. If unhealthy -> try to repair/recreate config
    6. If repair fails -> fallback to in-memory defaults
    7. If defaults fail -> fallback to hardcoded constants (handled by get_config_value_safe)

    Args:
        log_file_name (str, optional): AUTHORITATIVE log file name from main script
        script_name (str, optional): AUTHORITATIVE script name from main script

    Returns:
        dict: {
            'status': 'loaded' | 'created' | 'defaults' | 'hardcoded',
            'config': dict,  # Config data (may be empty dict if total failure)
            'issues': list,  # Any issues encountered
            'config_path': str,  # Path to config file
            'message': str   # Human-readable status message
        }
    """
    config_path = CONFIG_FILE_PATH
    all_issues = []

    # Step 1: Check if config file exists
    if not os.path.exists(config_path):
        # No config file - try to create one
        created, config_path, creation_issues = ensure_config_exists(config_path, log_file_name, script_name)
        all_issues.extend(creation_issues)

        if created:
            # Successfully created - validate and load it
            is_healthy, health_issues, config_data = validate_config_health(config_path)
            all_issues.extend(health_issues)

            if is_healthy and config_data:
                return {
                    'status': 'created',
                    'config': config_data,
                    'issues': all_issues,
                    'config_path': config_path,
                    'message': f"\u2705 Config created and loaded successfully from {config_path}"
                }

        # Config creation failed - fallback to in-memory defaults
        try:
            default_config_data = default_config(log_file_name, script_name)
            return {
                'status': 'defaults',
                'config': default_config_data,
                'issues': all_issues,
                'config_path': config_path,
                'message': f"\u26a0️  Config creation failed, using in-memory defaults (issues: {len(all_issues)})"
            }
        except Exception as e:
            all_issues.append(f"Failed to generate in-memory defaults: {e}")
            return {
                'status': 'hardcoded',
                'config': {},  # Empty dict - get_config_value_safe will use hardcoded constants
                'issues': all_issues,
                'config_path': config_path,
                'message': f"\u274c Total config failure, using hardcoded constants (issues: {len(all_issues)})"
            }

    # Step 2: Config file exists - validate health
    is_healthy, health_issues, config_data = validate_config_health(config_path)
    all_issues.extend(health_issues)

    if is_healthy and config_data:
        return {
            'status': 'loaded',
            'config': config_data,
            'issues': all_issues,
            'config_path': config_path,
            'message': f"\u2705 Config loaded successfully from {config_path}"
        }

    # Step 3: Config exists but is unhealthy - try to repair
    created, config_path, repair_issues = ensure_config_exists(config_path, log_file_name, script_name)
    all_issues.extend(repair_issues)

    if created:
        # Re-validate repaired config
        is_healthy, revalidation_issues, new_config_data = validate_config_health(config_path)
        all_issues.extend(revalidation_issues)

        if is_healthy and new_config_data:
            return {
                'status': 'created',
                'config': new_config_data,
                'issues': all_issues,
                'config_path': config_path,
                'message': f"\u2705 Config repaired and loaded successfully from {config_path}"
            }

    # Step 4: Repair failed - fallback to in-memory defaults
    try:
        default_config_data = default_config(log_file_name, script_name)
        return {
            'status': 'defaults',
            'config': default_config_data,
            'issues': all_issues,
            'config_path': config_path,
            'message': f"\u26a0️  Config repair failed, using in-memory defaults (issues: {len(all_issues)})"
        }
    except Exception as e:
        all_issues.append(f"Failed to generate in-memory defaults: {e}")

        # Step 5: Total failure - return empty dict (hardcoded constants will be used)
        return {
            'status': 'hardcoded',
            'config': {},  # Empty dict - get_config_value_safe will use hardcoded constants
            'issues': all_issues,
            'config_path': config_path,
                        'message': f"\u274c Total config system failure, using hardcoded constants (issues: {len(all_issues)})"
        }

def get_config_value_safe(config_dict, key_path, default=None):
    """
    Safe config value retrieval with fallback hierarchy:
    1. system.use_defaults -> skip custom
    2. custom.<section>.use_defaults -> skip that section's custom values
    3. custom values
    4. defaults section values
    5. legacy direct-section values
    6. provided default
    """
    if not config_dict or not isinstance(config_dict, dict):
        return default

    try:
        keys = key_path.split(".")
        if len(keys) < 2:
            return default

        section_name = keys[0]

        # Check system-wide use_defaults flag
        system_use_defaults = False
        if "system" in config_dict and isinstance(config_dict["system"], dict):
            system_use_defaults = config_dict["system"].get("use_defaults", False)

        # If not forced to use defaults, try custom section first
        if not system_use_defaults and "custom" in config_dict:
            custom_section = config_dict["custom"]

            # Check section-specific use_defaults flag
            section_use_defaults = False
            if isinstance(custom_section, dict) and section_name in custom_section:
                section_data = custom_section[section_name]
                if isinstance(section_data, dict):
                    section_use_defaults = section_data.get("use_defaults", False)

            # If section doesn't force defaults, try to get custom value
            if not section_use_defaults:
                value = custom_section
                for key in keys:
                    if isinstance(value, dict) and key in value:
                        value = value[key]
                    else:
                        value = None
                        break
                if value is not None:
                    return value

        # Check defaults section (config file defaults)
        if "defaults" in config_dict:
            value = config_dict["defaults"]
            for key in keys:
                if isinstance(value, dict) and key in value:
                    value = value[key]
                else:
                    value = None
                    break
            if value is not None:
                return value

        # Legacy format: direct access for backwards compatibility
        value = config_dict
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                break
        else:
            # Successfully traversed all keys in legacy layout
            return value

        # Final fallback to provided default
        return default

    except (AttributeError, KeyError, TypeError):
        return default

# ==================== CONFIG GETTER FUNCTIONS ====================

def get_config_with_defaults(config_dict, section_name):
    """
    Unified configuration getter with guaranteed defaults for any section.

    This function replaces all individual get_*_config_with_defaults functions
    by using section-specific configuration mappings and handlers.

    Args:
        config_dict (dict): Configuration dictionary from initialize_config_system()
        section_name (str): Config section name ('training', 'image', 'network', 'startup', 'dependencies', 'scrollview')

    Returns:
        dict: Complete configuration for the requested section
    """
    # Configuration mappings for each section
    config_specs = {
        'training': {
            'config_paths': {
                'max_iterations': ('training.max_iterations', MAX_ITERATIONS_DEFAULT),
                'learning_rate': ('training.learning_rate', LEARNING_RATE_DEFAULT),
                'target_error_rate': ('training.target_error_rate', TARGET_ERROR_RATE_DEFAULT),
                'debug_interval': ('training.debug_interval', DEBUG_INTERVAL_DEFAULT),
                'debug_interval_diagnostics': ('training.debug_interval_diagnostics', DEBUG_INTERVAL_DIAGNOSTICS_DEFAULT),
                'ratio_train': ('training.ratio_train', RATIO_TRAIN_DEFAULT),
                'max_image_mb': ('training.max_image_mb', MAX_IMAGE_MB_DEFAULT),
                'momentum': ('training.momentum', MOMENTUM_DEFAULT),
                'adam_beta': ('training.adam_beta', ADAM_BETA_DEFAULT),
                'adam_beta1': ('training.adam_beta1', ADAM_BETA1_DEFAULT),
                'adam_beta2': ('training.adam_beta2', ADAM_BETA2_DEFAULT),
                'weight_range': ('training.weight_range', WEIGHT_RANGE_DEFAULT),
                'net_mode': ('training.net_mode', NET_MODE_DEFAULT),
                'stability_test_renders': ('training.stability_test_renders', STABILITY_TEST_RENDERS_DEFAULT),
                'consensus_threshold': ('training.consensus_threshold', CONSENSUS_THRESHOLD_DEFAULT),
                'training_completion_threshold': ('training.training_completion_threshold', TRAINING_COMPLETION_THRESHOLD),
                'model_selection_delay': ('training.model_selection_delay', MODEL_SELECTION_DELAY),
                'accuracy_decimal_places': ('training.accuracy_decimal_places', ACCURACY_DECIMAL_PLACES)
            }
        },

        'image': {
            'config_paths': {
                'dpi': ('image.dpi', IMG_DPI_DEFAULT),
                'font_size': ('image.font_size', FONT_SIZE_DEFAULT),
                'cell_padding': ('image.cell_padding', CELL_PADDING_DEFAULT),
                'chars_per_line': ('image.chars_per_line', CHARS_PER_LINE_DEFAULT),
                'padding_x': ('image.padding_x', PADDING_X_DEFAULT),
                'padding_y': ('image.padding_y', PADDING_Y_DEFAULT),
                'image_height': ('image.image_height', IMAGE_HEIGHT_DEFAULT)
            }
        },

        'network': {
            'config_paths': {
                'architecture': ('network.architecture', NETWORK_ARCHITECTURE_DEFAULT),
                'net_spec': ('network.custom_spec', NET_SPEC)
            },
            'special_handler': '_handle_network_config'
        },

        'scrollview': {
            'config_paths': {
                'checked': ('scrollview_state.checked', SCROLLVIEW_STATE["checked"]),
                'available': ('scrollview_state.available', SCROLLVIEW_STATE["available"]),
                'path': ('scrollview_state.path', SCROLLVIEW_STATE["path"]),
                'last_checked': ('scrollview_state.last_checked', SCROLLVIEW_STATE["last_checked"]),
                'proc': ('scrollview_state.proc', SCROLLVIEW_STATE["proc"])
            }
        },

        'startup': {
            'config_paths': {
                'verbose': ('modes.verbose', VERBOSE_MODE),
                'debug': ('modes.debug', DEBUG_MODE),
                'print_logging': ('modes.print_logging', PRINT_MODE),
                'reset': ('modes.reset', RESET_MODE),
                'prompt': ('modes.prompt', False),
                'performance_env': ('performance.environment', PERFORMANCE_ENV_DEFAULTS),
                'font_preference_order': ('fonts.preference_order', FONT_PREFERENCE_DEFAULT),
                'max_run_log_files': ('logging.max_run_log_files', MAX_RUN_LOG_FILES),
                'master_log_size_threshold_mb': ('logging.master_log_size_threshold_mb', MASTER_LOG_SIZE_THRESHOLD // (1024 * 1024)),
                'tessdata_dir': ('paths.tessdata_dir', TESSDATA_DIR),
                'output_dir': ('paths.output_dir', OUTPUT_DIR),
                'fonts_dir': ('paths.fonts_dir', FONTS_DIR),
                'cache_dir': ('paths.cache_dir', CACHE_DIR),
                'base_traineddata': ('paths.base_traineddata', BASE_TRAINEDDATA),
                'max_iterations_default': ('training.max_iterations', MAX_ITERATIONS_DEFAULT),
                'learning_rate_default': ('training.learning_rate', LEARNING_RATE_DEFAULT),
                'network_architecture_default': ('network.architecture', NETWORK_ARCHITECTURE_DEFAULT)
            }
        },

        'dependencies': {
            'config_paths': {
                'package_install_timeout': ('dependencies.package_install_timeout', PACKAGE_INSTALL_TIMEOUT_DEFAULT),
                'tessdata_search_paths': ('dependencies.tessdata_search_paths', TESSDATA_SEARCH_PATHS_DEFAULT),
                'java8_search_paths': ('dependencies.java8_search_paths', JAVA8_SEARCH_PATHS_DEFAULT),
                'langdata_repo_url': ('dependencies.langdata_repo_url', LANGDATA_REPO_URL_DEFAULT),
                'tessdata_repo_url': ('dependencies.tessdata_repo_url', TESSDATA_REPO_URL_DEFAULT),
                'java_package_names': ('dependencies.java_package_names', JAVA_PACKAGE_NAMES_DEFAULT),
                'required_python_packages': ('dependencies.required_python_packages', REQUIRED_PYTHON_PACKAGES_DEFAULT),
                'tesseract_command_alternatives': ('dependencies.tesseract_command_alternatives', TESSERACT_COMMAND_ALTERNATIVES_DEFAULT),
                'text_2_image_command_alternatives': ('dependencies.text_2_image_command_alternatives', TEXT_2_IMAGE_COMMAND_ALTERNATIVES_DEFAULT),
                'combine_tessdata_command_alternatives': ('dependencies.combine_tessdata_command_alternatives', COMBINE_TESSDATA_COMMAND_ALTERNATIVES_DEFAULT),
                'lstmtraining_command_alternatives': ('dependencies.lstmtraining_command_alternatives', LSTMTRAINING_COMMAND_ALTERNATIVES_DEFAULT),
                'unicharset_extractor_command_alternatives': ('dependencies.unicharset_extractor_command_alternatives', UNICHARSET_EXTRACTOR_COMMAND_ALTERNATIVES_DEFAULT),
                'wordlist_2_dawg_command_alternatives': ('dependencies.wordlist_2_dawg_command_alternatives', WORDLIST_2_DAWG_COMMAND_ALTERNATIVES_DEFAULT),
                'dawg_2_wordlist_command_alternatives': ('dependencies.dawg_2_wordlist_command_alternatives', DAWG_2_WORDLIST_COMMAND_ALTERNATIVES_DEFAULT),
                'mftraining_command_alternatives': ('dependencies.mftraining_command_alternatives', MFTRAINING_COMMAND_ALTERNATIVES_DEFAULT),
                'cntraining_command_alternatives': ('dependencies.cntraining_command_alternatives', CNTRAINING_COMMAND_ALTERNATIVES_DEFAULT),
                'shapeclustering_command_alternatives': ('dependencies.shapeclustering_command_alternatives', SHAPECLUSTERING_COMMAND_ALTERNATIVES_DEFAULT)
            }
        }
    }

    if section_name not in config_specs:
        raise ValueError(f"Unknown config section: {section_name}. Available: {list(config_specs.keys())}")

    spec = config_specs[section_name]

    try:
        # Build result dictionary using config paths
        result = {}
        for key, (config_path, default_value) in spec['config_paths'].items():
            result[key] = get_config_value_safe(config_dict, config_path, default_value)

        # Apply special handler if present
        if 'special_handler' in spec:
            if spec['special_handler'] == '_handle_network_config':
                result = _handle_network_config(result)

        return result

    except Exception:
        # Emergency fallback - extract defaults from config paths
        fallback_result = {}
        for key, (config_path, default_value) in spec['config_paths'].items():
            fallback_result[key] = default_value

        # Apply special handler fallback if needed
        if section_name == 'network':
            fallback_result = _handle_network_config_fallback(fallback_result)

        return fallback_result

def _handle_network_config(result, use_fallback=False):
    """Special handler for network configuration validation."""
    # Check if custom_spec (net_spec) is already provided
    custom_spec = result.get('net_spec')
    
    if custom_spec and isinstance(custom_spec, str) and custom_spec.strip():
        # Custom spec provided - use it and mark architecture as custom
        result['architecture'] = 'custom'
        result['config'] = {
            'template': custom_spec.strip(),
            'description': 'Custom user-defined network specification',
            'complexity_score': 0
        }
        result['template'] = custom_spec.strip()
        return result
    
    # No custom spec - use tier-based architecture
    if use_fallback:
        # Use fallback architecture directly
        architecture = NETWORK_ARCHITECTURE_FALLBACK
    else:
        architecture = result['architecture']
        # Validate architecture exists in our configs
        if architecture not in NETWORK_CONFIGS:
            architecture = NETWORK_ARCHITECTURE_FALLBACK

    result['architecture'] = architecture

    # Add computed fields with safe access
    if architecture in NETWORK_CONFIGS:
        result['config'] = NETWORK_CONFIGS[architecture]
        result['template'] = NETWORK_CONFIGS[architecture]['template']
    else:
        result['config'] = {}
        result['template'] = NET_SPEC

    return result

def _handle_network_config_fallback(result):
    """Fallback handler for network configuration."""
    return _handle_network_config(result, use_fallback=True)

def get_config_with_default_fallback_unified(config_dict, section_name, use_defaults_key=None):
    """
    Unified configuration getter with proper fallback hierarchy.

    Fallback Order:
    1. Custom config values (from config file custom section)
    2. Default config values (from config file defaults section)
    3. Hardcoded imports values (constants defined in imports file)

    Args:
        config_dict (dict): Configuration dictionary from initialize_config_system()
        section_name (str): Config section name ('training', 'image', 'network', 'startup', 'dependencies')
        use_defaults_key (str, optional): Key path for use_defaults flag. If None, uses '{section_name}.use_defaults'

    Returns:
        dict: Configuration values with appropriate fallback applied and 'source' metadata
    """
    if use_defaults_key is None:
        use_defaults_key = f'{section_name}.use_defaults'

    # Check global use_defaults flag first - if true, skip custom and go to defaults
    global_use_defaults = get_config_value_safe(config_dict, 'system.use_defaults', False)

    if global_use_defaults:
        # Skip custom, try defaults then hardcoded
        return _get_with_fallback_chain(config_dict, section_name, skip_custom=True)

    # Check section-specific use_defaults flag
    section_use_defaults = get_config_value_safe(config_dict, use_defaults_key, False)

    if section_use_defaults:
        # Skip custom, try defaults then hardcoded
        return _get_with_fallback_chain(config_dict, section_name, skip_custom=True)

    # Normal fallback chain: custom → defaults → hardcoded
    return _get_with_fallback_chain(config_dict, section_name, skip_custom=False)

def _get_with_fallback_chain(config_dict, section_name, skip_custom=False):
    """
    Execute the proper fallback chain: custom → defaults → hardcoded.

    Args:
        config_dict (dict): Configuration dictionary
        section_name (str): Config section name
        skip_custom (bool): If True, skip custom values and start with defaults

    Returns:
        dict: Configuration values with 'source' metadata
    """
    # Step 1: Try custom config values (unless skipped)
    if not skip_custom:
        try:
            custom_values = _get_custom_config_values(config_dict, section_name)
            if _validate_config_values(custom_values):
                custom_values['source'] = 'custom'
                return custom_values
        except Exception:
            pass  # Continue to next fallback level

    # Step 2: Try default config values (from config file defaults section)
    try:
        default_values = _get_default_config_values(config_dict, section_name)
        if _validate_config_values(default_values):
            default_values['source'] = 'defaults'
            return default_values
    except Exception:
        pass  # Continue to next fallback level

    # Step 3: Fall back to hardcoded imports values (final fallback)
    hardcoded_values = _get_hardcoded_config_values(section_name)
    hardcoded_values['source'] = 'hardcoded'
    return hardcoded_values

def _get_custom_config_values(config_dict, section_name):
    """Get custom config values from config file custom section."""
    # This extracts values from the custom.{section_name} section of the config
    custom_section = get_config_value_safe(config_dict, f'custom.{section_name}', {})
    if not custom_section or not isinstance(custom_section, dict):
        raise ValueError(f"No valid custom section found for {section_name}")

    # Convert custom section values to the expected format
    return _convert_config_section_to_result(custom_section, section_name)

def _get_default_config_values(config_dict, section_name):
    """Get default config values from config file defaults section."""
    # This extracts values from the defaults.{section_name} section of the config
    defaults_section = get_config_value_safe(config_dict, f'defaults.{section_name}', {})
    if not defaults_section or not isinstance(defaults_section, dict):
        raise ValueError(f"No valid defaults section found for {section_name}")

    # Convert defaults section values to the expected format
    return _convert_config_section_to_result(defaults_section, section_name)

def _get_hardcoded_config_values(section_name):
    """Get hardcoded config values from imports file constants (final fallback)."""
    # Define base training config once to avoid duplication
    base_training_config = {
        'max_iterations': MAX_ITERATIONS_DEFAULT,
        'learning_rate': LEARNING_RATE_DEFAULT,
        'target_error_rate': TARGET_ERROR_RATE_DEFAULT,
        'debug_interval': DEBUG_INTERVAL_DEFAULT,
        'debug_interval_diagnostics': DEBUG_INTERVAL_DIAGNOSTICS_DEFAULT,
        'ratio_train': RATIO_TRAIN_DEFAULT,
        'max_image_mb': MAX_IMAGE_MB_DEFAULT,
        'momentum': MOMENTUM_DEFAULT,
        'adam_beta': ADAM_BETA_DEFAULT,
        'adam_beta1': ADAM_BETA1_DEFAULT,
        'adam_beta2': ADAM_BETA2_DEFAULT,
        'weight_range': WEIGHT_RANGE_DEFAULT,
        'net_mode': NET_MODE_DEFAULT,
        'stability_test_renders': STABILITY_TEST_RENDERS_DEFAULT,
        'consensus_threshold': CONSENSUS_THRESHOLD_DEFAULT,
        'training_completion_threshold': TRAINING_COMPLETION_THRESHOLD,
        'model_selection_delay': MODEL_SELECTION_DELAY,
        'accuracy_decimal_places': ACCURACY_DECIMAL_PLACES
    }

    # This is our final fallback - use the hardcoded constants from imports file
    hardcoded_values_map = {
        'training': base_training_config,
        'network': {
            'architecture': NETWORK_ARCHITECTURE_DEFAULT,
            'config': NETWORK_CONFIGS[NETWORK_ARCHITECTURE_DEFAULT] if NETWORK_ARCHITECTURE_DEFAULT in NETWORK_CONFIGS else {},
            'net_spec': NET_SPEC,
            'template': NETWORK_CONFIGS[NETWORK_ARCHITECTURE_DEFAULT]['template'] if NETWORK_ARCHITECTURE_DEFAULT in NETWORK_CONFIGS else NET_SPEC
        },
        'startup': {
            'verbose': False,
            'debug': False,
            'print_logging': False,
            'reset': RESET_MODE,
            'prompt': False,
            'performance_env': PERFORMANCE_ENV_DEFAULTS,
            'font_preference_order': FONT_PREFERENCE_DEFAULT,
            'max_run_log_files': MAX_RUN_LOG_FILES,
            'master_log_size_threshold_mb': MASTER_LOG_SIZE_THRESHOLD // (1024 * 1024),
            'tessdata_dir': TESSDATA_DIR,
            'output_dir': OUTPUT_DIR,
            'fonts_dir': FONTS_DIR,
            'cache_dir': CACHE_DIR,
            'base_traineddata': BASE_TRAINEDDATA,
            # Reuse training defaults for these fields
            'max_iterations_default': base_training_config['max_iterations'],
            'learning_rate_default': base_training_config['learning_rate'],
            'network_architecture_default': NETWORK_ARCHITECTURE_DEFAULT
        },
        'dependencies': {
            'package_install_timeout': PACKAGE_INSTALL_TIMEOUT_DEFAULT,
            'tessdata_search_paths': TESSDATA_SEARCH_PATHS_DEFAULT,
            'java8_search_paths': JAVA8_SEARCH_PATHS_DEFAULT,
            'langdata_repo_url': LANGDATA_REPO_URL_DEFAULT,
            'tessdata_repo_url': TESSDATA_REPO_URL_DEFAULT,
            'java_package_names': JAVA_PACKAGE_NAMES_DEFAULT,
            'required_python_packages': REQUIRED_PYTHON_PACKAGES_DEFAULT,
            'tesseract_command_alternatives': TESSERACT_COMMAND_ALTERNATIVES_DEFAULT,
            'text_2_image_command_alternatives': TEXT_2_IMAGE_COMMAND_ALTERNATIVES_DEFAULT,
            'combine_tessdata_command_alternatives': COMBINE_TESSDATA_COMMAND_ALTERNATIVES_DEFAULT,
            'lstmtraining_command_alternatives': LSTMTRAINING_COMMAND_ALTERNATIVES_DEFAULT,
            'unicharset_extractor_command_alternatives': UNICHARSET_EXTRACTOR_COMMAND_ALTERNATIVES_DEFAULT,
            'wordlist_2_dawg_command_alternatives': WORDLIST_2_DAWG_COMMAND_ALTERNATIVES_DEFAULT,
            'dawg_2_wordlist_command_alternatives': DAWG_2_WORDLIST_COMMAND_ALTERNATIVES_DEFAULT,
            'mftraining_command_alternatives': MFTRAINING_COMMAND_ALTERNATIVES_DEFAULT,
            'cntraining_command_alternatives': CNTRAINING_COMMAND_ALTERNATIVES_DEFAULT,
            'shapeclustering_command_alternatives': SHAPECLUSTERING_COMMAND_ALTERNATIVES_DEFAULT
        },
        'image': {
            'dpi': IMG_DPI_DEFAULT,
            'font_size': FONT_SIZE_DEFAULT,
            'cell_padding': CELL_PADDING_DEFAULT,
            'chars_per_line': CHARS_PER_LINE_DEFAULT,
            'padding_x': PADDING_X_DEFAULT,
            'padding_y': PADDING_Y_DEFAULT,
            'image_height': IMAGE_HEIGHT_DEFAULT
        },
        'scrollview': {
            'checked': SCROLLVIEW_STATE["checked"],
            'available': SCROLLVIEW_STATE["available"],
            'path': SCROLLVIEW_STATE["path"],
            'last_checked': SCROLLVIEW_STATE["last_checked"],
            'proc': SCROLLVIEW_STATE["proc"]
        }
    }

    if section_name not in hardcoded_values_map:
        raise ValueError(f"Unknown config section: {section_name}. Available: {list(hardcoded_values_map.keys())}")

    return hardcoded_values_map[section_name].copy()

def _convert_config_section_to_result(config_section, section_name):
    """Convert a config file section to the expected result format."""
    # For most sections, this is a direct copy
    # For network section, we need special handling
    if section_name == 'network':
        result = config_section.copy()
        # Apply network validation if needed
        if 'architecture' in result:
            result = _handle_network_config(result)
        return result
    else:
        return config_section.copy()

def _validate_config_values(values):
    """Validate that config values are reasonable (not all None/empty)."""
    if not values or not isinstance(values, dict):
        return False

    # Check if at least some values are non-None
    non_none_values = [v for v in values.values() if v is not None]
    return len(non_none_values) > len(values) * 0.5  # At least 50% non-None


# ==================== MAIN CONFIG LOADER ====================
# Main interface for loading all configuration sections

def get_all_config_with_defaults(log_file_name=None, script_name=None):
    """
    One-stop function to get all configuration values with authoritative version data.

    This is the main interface function that provides all necessary configuration
    values in a single call, implementing proper fallback hierarchies using the
    unified config getter functions. Automatically falls back to fallback functions
    if primary config loading fails.

    Args:
        log_file_name (str, optional): AUTHORITATIVE log file name from main script
        script_name (str, optional): AUTHORITATIVE script name from main script

    Returns:
        dict: {
            'system': dict,        # Results from initialize_config_system()
            'startup': dict,       # Startup/CLI configuration
            'training': dict,      # Training parameters
            'image': dict,         # Image generation parameters
            'network': dict,       # Network architecture configuration
            'dependencies': dict,  # Dependency configuration
            'scrollview': dict,    # ScrollView configuration
            'status_message': str  # Human-readable status for logging
        }
    """
    try:
        # PRIMARY: Try normal config loading first
        system_result = initialize_config_system(log_file_name, script_name)
        config_dict = system_result['config']

        # Get all configuration sections using unified getter (get_config_with_defaults)
        startup_config = get_config_with_defaults(config_dict, 'startup')
        training_config = get_config_with_defaults(config_dict, 'training')
        image_config = get_config_with_defaults(config_dict, 'image')
        network_config = get_config_with_defaults(config_dict, 'network')
        dependencies_config = get_config_with_defaults(config_dict, 'dependencies')
        scrollview_config = get_config_with_defaults(config_dict, 'scrollview')

        # Override startup config with CLI flags (CLI has highest priority)
        (verbose_mode, debug_mode, print_mode, reset_mode, prompt_mode, train_now_mode, help_mode,
         dry_run_mode, dry_run_fail_mode, dry_run_mixed_mode, dry_run_create_placeholders) = resolve_execution_flags()
        startup_config['verbose'] = verbose_mode
        startup_config['debug'] = debug_mode
        startup_config['print_logging'] = print_mode
        startup_config['reset'] = reset_mode
        startup_config['prompt'] = prompt_mode

        return {
            'system': system_result,
            'startup': startup_config,
            'training': training_config,
            'image': image_config,
            'network': network_config,
            'dependencies': dependencies_config,
            'scrollview': scrollview_config,
            'status_message': system_result['message']
        }

    except Exception as primary_error:
        # FALLBACK: Try fallback config loading with enhanced error handling
        try:
            # Initialize system with fallback tolerance
            system_result = initialize_config_system(log_file_name, script_name)
            config_dict = system_result['config']

            # Use unified fallback function directly (with source tracking for debugging)
            startup_config = get_config_with_default_fallback_unified(config_dict, 'startup')
            training_config = get_config_with_default_fallback_unified(config_dict, 'training')
            image_config = get_config_with_default_fallback_unified(config_dict, 'image')
            network_config = get_config_with_default_fallback_unified(config_dict, 'network')
            dependencies_config = get_config_with_default_fallback_unified(config_dict, 'dependencies')
            scrollview_config = get_config_with_default_fallback_unified(config_dict, 'scrollview')

            # Override startup config with CLI flags (CLI has highest priority)
            (verbose_mode, debug_mode, print_mode, reset_mode, prompt_mode, train_now_mode, help_mode,
             dry_run_mode, dry_run_fail_mode, dry_run_mixed_mode, dry_run_create_placeholders) = resolve_execution_flags()
            startup_config['verbose'] = verbose_mode
            startup_config['debug'] = debug_mode
            startup_config['print_logging'] = print_mode
            startup_config['reset'] = reset_mode
            startup_config['prompt'] = prompt_mode

            fallback_message = f"Configuration loaded with fallback (primary error: {str(primary_error)[:100]}...)"

            return {
                'system': system_result,
                'startup': startup_config,
                'training': training_config,
                'image': image_config,
                'network': network_config,
                'dependencies': dependencies_config,
                'scrollview': scrollview_config,
                'status_message': fallback_message
            }

        except Exception as fallback_error:
            # ULTIMATE FALLBACK: Use hardcoded constants if everything fails
            raise Exception(f"Both primary and fallback config loading failed. Primary: {primary_error}. Fallback: {fallback_error}")

# ====================  MAIN ENTRY POINTS ====================
# Main functions for script integration (depends on all above)

def config_main(log_file_name=None, script_name=None, operation_mode='complete'):
    """
    Unified configuration management for main script usage.

    Handles config file operations, data loading, and global variable extraction
    with comprehensive fallback logic and error handling.

    Args:
        log_file_name (str, optional): Log file name from main script
        script_name (str, optional): Script name from main script
        operation_mode (str): 'complete' (default), 'file_only', or 'data_only'

    Returns:
        dict: {
            'file': dict,              # File operations results (when requested)
            'data': dict,              # Configuration data (when requested)
            'success': bool,           # Overall operation success
            'ready_for_training': bool # Training pipeline readiness
        }

    Usage:
        config = config_main(LOG_FILE_NAME, SCRIPT_NAME)
        MAX_ITERATIONS = config['data']['training']['max_iterations']
    """

    # Initialize result structure
    result = {
        'success': True,
        'operation_mode': operation_mode,
        'ready_for_training': False,
        'issues': []
    }

    try:
        # === FILE OPERATIONS ===
        if operation_mode in ['complete', 'file_only']:
            # Call initialize_config_system directly instead of config_file_main
            system_result = initialize_config_system(log_file_name, script_name)

            # Convert system_result to file result format for compatibility
            file_created = system_result['status'] == 'created'
            file_repaired = 'repaired' in system_result.get('message', '')
            file_success = system_result['status'] in ['loaded', 'created']

            result['file'] = {
                'success': file_success,
                'status': system_result['status'],
                'config_path': system_result['config_path'],
                'issues': system_result['issues'],
                'message': system_result['message'],
                'file_created': file_created,
                'file_repaired': file_repaired,
                'validation_passed': file_success
            }

            if not file_success:
                result['success'] = False
                result['issues'].extend(system_result['issues'])

        # === DATA OPERATIONS ===
        if operation_mode in ['complete', 'data_only']:
            data_result = get_all_config_with_defaults(log_file_name, script_name)
            result['data'] = data_result

            # Check data loading success - system section uses 'status' not 'success'
            system_status = data_result.get('system', {}).get('status', 'failed')
            system_success = system_status in ['loaded', 'created']
            if not system_success:
                result['success'] = False
                system_issues = data_result.get('system', {}).get('issues', [])
                result['issues'].extend(system_issues)

        # === OVERALL STATUS ASSESSMENT ===
        if operation_mode == 'complete':
            file_ok = result.get('file', {}).get('success', True)
            # Check system status for data success
            system_status = result.get('data', {}).get('system', {}).get('status', 'failed')
            data_ok = system_status in ['loaded', 'created']
            result['ready_for_training'] = file_ok and data_ok and result['success']
        elif operation_mode == 'file_only':
            result['ready_for_training'] = result.get('file', {}).get('success', False)
        elif operation_mode == 'data_only':
            # Check system status for data success
            system_status = result.get('data', {}).get('system', {}).get('status', 'failed')
            result['ready_for_training'] = system_status in ['loaded', 'created']

        return result

    except Exception as e:
        # Comprehensive error handling for unified function
        return {
            'success': False,
            'operation_mode': operation_mode,
            'ready_for_training': False,
            'issues': [f"Config system failure: {str(e)}"],
            'file': {'success': False, 'status': 'error', 'issues': [str(e)]},
            'data': {'system': {'success': False, 'issues': [str(e)]}}
        }

#end of config file management

