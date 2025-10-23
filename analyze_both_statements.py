
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Any


# Dynamic section boundaries - automatically detected from log_section_header() calls
SECTIONS = {}  # Will be populated by detect_section_boundaries()

# Target function patterns - using regex to catch any both_xx or terminal_user_xx functions
BOTH_PATTERN = re.compile(r'\bboth_(\w+)\(')
TERMINAL_USER_PATTERN = re.compile(r'\bterminal_user_(\w+)\(')

# Function types for categorization
VERBOSE_FUNCTIONS = {"terminal_user_status"}  # Functions that generate verbose output
CRITICAL_FUNCTIONS = {"terminal_user_error", "terminal_user_critical", "terminal_user_warning"}
STRUCTURAL_FUNCTIONS = {"terminal_user_section"}
OTHER_FUNCTIONS = set()

# Encoding issue characters (malformed UTF-8)
ENCODING_ISSUE_CHARS = ["ð", "â", "Š", "Œ", "ÿ"]

# Malformed Unicode escape sequence patterns
MALFORMED_UNICODE_PATTERN = re.compile(r'\\U[0-9A-Fa-f]{10}')  # 10 hex digits instead of 8
VALID_UNICODE_PATTERN = re.compile(r'\\U[0-9A-Fa-f]{8}')  # Correct 8 hex digits


def detect_section_boundaries(file_path: str) -> Dict[str, Tuple[int, int]]:
    """
    Detect section boundaries by finding "end of" comments and working backwards to find the section start.
    
    Args:
        file_path: Path to the Python file to analyze
        
    Returns:
        Dictionary mapping section names to (start_line, end_line) tuples
    """
    sections = {}
    
    # Read the file and find all "end of" comments
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Pattern to match "end of" section comments
    end_pattern = re.compile(r'^\s*#\s*[Ee]nd\s+of\s+(.+?)(?:\s+module|\s+section)?\s*$', re.IGNORECASE)
    
    # Find all section end markers
    section_ends = []
    for line_num, line in enumerate(lines, 1):
        match = end_pattern.search(line)
        if match:
            section_description = match.group(1).strip()
            section_ends.append((line_num, section_description))
            print(f"  Found section end: '{section_description}' at line {line_num}")
    
    # Map section descriptions to standardized names
    section_mapping = {
        "logging infastructure & config": "LOGGING & INFRASTRUCTURE",
        "dependency checks & validation": "DEPENDENCY VALIDATION",
        "network architecture": "NETWORK ARCHITECTURE CONFIGURATIONS",
        "character_processing": "CHARACTER PROCESSING FUNCTIONS",
        "glyph cache": "GLYPH CACHE FUNCTIONS",
        "png rendering & box generation": "PNG RENDERING & BOX GENERATION",
        "unicharset generation": "UNICHARSET GENERATION",
        "LSTMF processing": "LSTMF PROCESSING",
        "proto model creation": "PROTO MODEL & TRAINING SETUP",
        "diagnostics & testing": "DIAGNOSTICS & TESTING",
        "training environment setup": "TRAINING & ENVIRONMENT SETUP",
        "training execution & monitoring": "TRAINING EXECUTION & MONITORING",
        "training orchestration & fallback": "TRAINING ORCHESTRATION & FALLBACK",
        "final model creation": "END TRAINING & CREATE MODEL"
    }
    
    # Create sections based on end markers
    previous_end = 0
    for i, (end_line, section_desc) in enumerate(section_ends):
        # Normalize the section description
        normalized_section = None
        for key, value in section_mapping.items():
            if key.lower() in section_desc.lower():
                normalized_section = value
                break
        
        if not normalized_section:
            print(f"  Unknown section description: '{section_desc}'")
            continue
        
        # Find the start of this section (after the previous section's end)
        start_line = previous_end + 1
        
        # Look for a more precise start by finding the commented log_section_header
        for search_line in range(max(1, previous_end), end_line):
            line_content = lines[search_line - 1].strip()
            if f'#log_section_header("{normalized_section}")' in line_content:
                start_line = search_line
                break
        
        sections[normalized_section] = (start_line, end_line)
        print(f"  Section: '{normalized_section}' -> lines {start_line}-{end_line}")
        previous_end = end_line
    
    return sections


def extract_message_content(raw_args: str) -> Tuple[str, str]:
    """
    Extract readable message content from function arguments.
    Shows Unicode escapes instead of converting to emojis for better regex searching.

    Args:
        raw_args (str): Raw argument string from function call

    Returns:
        tuple: (message_content, statement_type)
    """
    raw_args = raw_args.strip()

    if not raw_args:
        return "(empty)", "empty"

    # Simple string literal with single or double quotes
    if (raw_args.startswith('"') and raw_args.endswith('"')) or (raw_args.startswith("'") and raw_args.endswith("'")):
        message = raw_args[1:-1]
        return message, "string"

    # Check for concatenation and formatting first
    has_concatenation = "+" in raw_args and ('"' in raw_args or "'" in raw_args)
    has_formatting = "%" in raw_args and ('"' in raw_args or "'" in raw_args)
    is_fstring = raw_args.startswith('f"') or raw_args.startswith("f'")

    # F-string
    if is_fstring:
        if len(raw_args) < 3:
            return raw_args, "f-string"
        quote_char = raw_args[1]
        if len(raw_args) > 2 and raw_args.endswith(quote_char):
            message = raw_args[2:-1]
            return message, "f-string"
        # Handle complex case - find matching quote, respecting escapes
        pos = 2
        while pos < len(raw_args):
            if raw_args[pos] == quote_char:
                if pos > 2 and raw_args[pos - 1] == "\\":
                    backslash_count = 0
                    check_pos = pos - 1
                    while check_pos >= 2 and raw_args[check_pos] == "\\":
                        backslash_count += 1
                        check_pos -= 1
                    if backslash_count % 2 == 1:
                        pos += 1
                        continue
                message = raw_args[2:pos]
                return message, "f-string"
            pos += 1
        message = raw_args[2:]
        return message, "f-string"

    if has_concatenation:
        return raw_args, "concatenation"
    if has_formatting:
        return raw_args, "formatting"

    return raw_args, "variable/expression"


def has_encoding_issues(message: str) -> bool:
    """Check if a message contains encoding issue characters or malformed Unicode escape sequences."""
    # Check for malformed UTF-8 characters
    has_utf8_issues = any(char in message for char in ENCODING_ISSUE_CHARS)
    
    # Check for malformed Unicode escape sequences (10 hex digits instead of 8)
    has_malformed_unicode = bool(MALFORMED_UNICODE_PATTERN.search(message))
    
    return has_utf8_issues or has_malformed_unicode


def translate_unicode_escapes_to_emojis(text: str) -> str:
    """
    Translate Unicode escape sequences (\U0001F4CA) to visible emojis.
    
    Args:
        text (str): Text containing Unicode escape sequences
        
    Returns:
        str: Text with Unicode escapes converted to visible emojis
    """
    import re
    
    def unicode_replace(match):
        unicode_str = match.group(0)
        try:
            # Extract the hex part and convert to character
            hex_part = unicode_str[2:]  # Remove \U prefix
            codepoint = int(hex_part, 16)
            return chr(codepoint)
        except (ValueError, OverflowError):
            # If conversion fails, return the original escape sequence
            return unicode_str
    
    # Replace valid Unicode escape sequences with actual characters
    result = VALID_UNICODE_PATTERN.sub(unicode_replace, text)
    
    # Also handle common shortened forms like \u26A0 (4 hex digits)
    short_unicode_pattern = re.compile(r'\\u[0-9A-Fa-f]{4}')
    def short_unicode_replace(match):
        unicode_str = match.group(0)
        try:
            hex_part = unicode_str[2:]  # Remove \u prefix
            codepoint = int(hex_part, 16)
            return chr(codepoint)
        except (ValueError, OverflowError):
            return unicode_str
    
    result = short_unicode_pattern.sub(short_unicode_replace, result)
    
    return result


def count_encoding_issues(organized_statements: Dict[str, List[Dict[str, Any]]]) -> int:
    """Count total encoding issues across all organized statements."""
    return sum(len([stmt for stmt in statements if stmt.get("has_encoding_issues", False)]) for statements in organized_statements.values())


def organize_statements_by_section(statements: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Organize statements by code sections - includes all sections."""
    organized = {}
    
    # Add all detected sections plus "Other/Outside Ranges" 
    for section_name in SECTIONS.keys():
        organized[section_name] = []
    organized["Other/Outside Ranges"] = []

    for statement in statements:
        line_num = statement["line_num"]
        placed = False

        # Check which section this statement belongs to
        for section_name, (start_line, end_line) in SECTIONS.items():
            if start_line <= line_num <= end_line:
                organized[section_name].append(statement)
                placed = True
                break

        # Handle statements outside defined ranges
        if not placed:
            organized["Other/Outside Ranges"].append(statement)

    return organized


def analyze_both_statements(file_path: str) -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    """
    Analyze all both_xxx and terminal_user_xxx statements in the file and organize by sections.

    Args:
        file_path (str): Path to the Python file to analyze

    Returns:
        tuple: (organized_statements dict, total_count int)
    """
    # Dynamically detect section boundaries from log_section_header() calls
    global SECTIONS
    SECTIONS = detect_section_boundaries(file_path)
    
    print(f"Detected {len(SECTIONS)} sections dynamically:")
    for name, (start, end) in sorted(SECTIONS.items(), key=lambda x: x[1][0]):
        print(f"  • {name}: lines {start}-{end}")
    
    # Read the file
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if not lines:
        raise ValueError("File appears to be empty or unreadable.")

    # Basic check for Python content
    python_indicators = ["def ", "import ", "class ", "if ", "for ", "while ", "#"]
    has_python_content = any(any(indicator in line for indicator in python_indicators) for line in lines[:min(50, len(lines))])

    if not has_python_content:
        print("Warning: File doesn't appear to contain Python code. Proceeding anyway...")

    # Find all both_xxx and terminal_user_xxx statements using regex pattern matching
    both_statements = []

    for line_num, line in enumerate(lines, 1):
        # Skip function definitions, comments, and docstring examples
        line_stripped = line.strip()
        if (line_stripped.startswith("#") or 
            "def both_" in line or 
            "def terminal_user_" in line or
            ">>>" in line_stripped):  # Skip docstring examples
            continue

        # Search for both patterns
        both_match = BOTH_PATTERN.search(line)
        terminal_match = TERMINAL_USER_PATTERN.search(line)
        
        # Process either match found
        for match, pattern_type in [(both_match, "both"), (terminal_match, "terminal_user")]:
            if match:
                func_name = match.group(0)[:-1]  # Remove the opening parenthesis
                
                # Verify this is actually a function call
                match_start = match.start()
                if match_start > 0:
                    prev_char = line[match_start - 1]
                    if prev_char.isalnum() or prev_char == "_":
                        continue

                # Extract the argument content
                start_paren = match.end() - 1
                
                # Find the closing parenthesis (handle nested parens and multi-line)
                paren_count = 1
                end_pos = start_paren + 1
                current_line_content = line
                additional_lines = 0

                while end_pos < len(current_line_content) and paren_count > 0:
                    if current_line_content[end_pos] == "(":
                        paren_count += 1
                    elif current_line_content[end_pos] == ")":
                        paren_count -= 1
                    end_pos += 1

                # If parentheses not closed and we have more lines, continue reading
                while paren_count > 0 and line_num + additional_lines < len(lines):
                    additional_lines += 1
                    next_line_index = line_num + additional_lines - 1
                    if next_line_index >= len(lines):
                        break
                    next_line = lines[next_line_index]
                    current_line_content += " " + next_line.strip()

                    # Continue searching for closing parenthesis
                    while end_pos < len(current_line_content) and paren_count > 0:
                        if current_line_content[end_pos] == "(":
                            paren_count += 1
                        elif current_line_content[end_pos] == ")":
                            paren_count -= 1
                        end_pos += 1

                    if additional_lines > 5:  # Safety limit
                        break

                if paren_count == 0:
                    raw_args = current_line_content[start_paren + 1 : end_pos - 1].strip()
                else:
                    raw_args = current_line_content[start_paren + 1:].strip()

                # Validate raw_args is complete - if it looks truncated, try to fix
                if raw_args.startswith('f"') and not raw_args.endswith('"'):
                    # Try to find the complete f-string by looking for closing quote
                    complete_line = line.strip()
                    if complete_line.count('"') >= 2:  # Has opening and closing quotes
                        # Extract from original line to get complete f-string
                        f_string_start = complete_line.find('f"')
                        if f_string_start >= 0:
                            quote_end = complete_line.rfind('")')
                            if quote_end > f_string_start:
                                raw_args = complete_line[f_string_start:quote_end + 1]

                # Extract readable message content and statement type
                message, statement_type = extract_message_content(raw_args)

                both_statements.append(
                    {
                        "line_num": line_num,
                        "function": func_name,
                        "message": message,
                        "statement_type": statement_type,
                        "full_line": line.strip(),
                        "raw_args": raw_args,
                        "has_encoding_issues": has_encoding_issues(message),
                    }
                )
                break

    # Organize by sections
    organized_statements = organize_statements_by_section(both_statements)
    return organized_statements, len(both_statements)


def generate_python_replacements_report(organized_statements: Dict[str, List[Dict[str, Any]]], output_file: str) -> None:
    """
    Generate Python-formatted find/replace pairs organized with all replaces at top, finds at bottom.
    
    Creates organized output:
    1. All REPLACE patterns grouped at the top by section
    2. All FIND patterns grouped at the bottom by section
    3. Uses analysis target state directly instead of function-based rules
    
    Args:
        organized_statements (dict): Statements organized by section
        output_file (str): Path to output Python replacements file
    """
    # Load target indentation states from analysis file
    analysis_file = "both_statements_analysis.md"
    target_indentation = {}
    
    if os.path.exists(analysis_file):
        with open(analysis_file, 'r', encoding='utf-8') as f:
            analysis_content = f.read()
        
        # Extract target indentation states from analysis
        import re
        analysis_matches = re.findall(r'\*\*Line (\d+)\*\*.*?\{(INDENT_L\d)\}\\U', analysis_content)
        for line_num_str, indent_level in analysis_matches:
            target_indentation[int(line_num_str)] = indent_level
        
        print(f"  Loaded {len(target_indentation)} target indentation states from analysis")
    else:
        print(f"  Warning: Analysis file {analysis_file} not found, using function-based rules")
        # Fallback to function-based rules if analysis file not available
        target_indentation = {}
    
    # Collect all terminal_user_* function calls across all sections
    all_terminal_statements = []
    for section_name, statements in organized_statements.items():
        if not statements:
            continue
            
        # Filter for ALL terminal_user_* function calls (exclude function definitions)
        terminal_statements = [
            stmt for stmt in statements 
            if stmt['function'].startswith('terminal_user_') and not stmt['full_line'].strip().startswith('def ')
        ]
        
        if terminal_statements:
            # Add section info to each statement
            for stmt in terminal_statements:
                stmt['section_name'] = section_name
            all_terminal_statements.extend(terminal_statements)
    
    # Sort all statements by line number
    all_terminal_statements.sort(key=lambda x: x["line_num"])
    
    # Group by section for organized output
    sections_with_statements: Dict[str, List[Dict[str, Any]]] = {}
    for stmt in all_terminal_statements:
        section_name = stmt['section_name']
        if section_name not in sections_with_statements:
            sections_with_statements[section_name] = []
        sections_with_statements[section_name].append(stmt)
    
    output_path = Path(output_file)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("# SYSTEMATIC INDENTATION FIXES - PYTHON REPLACEMENTS\n")
        f.write("# Generated from terminal output analysis\n\n")
        
        # ========================================
        # PART 1: ALL REPLACE PATTERNS
        # ========================================
        f.write("# " + "=" * 80 + "\n")
        f.write("# REPLACE PATTERNS (CORRECTED INDENTATION)\n")
        f.write("# " + "=" * 80 + "\n\n")
        
        for stmt in all_terminal_statements:
            message = stmt['message']
            function = stmt['function']
            line_num = stmt['line_num']
            raw_args = stmt['raw_args']
            
            # Apply indentation correction using target analysis state
            if line_num in target_indentation:
                # Use specific target indentation from analysis
                target_indent = target_indentation[line_num]
                import re
                # Create corrected f-string by replacing INDENT_L* in the raw f-string
                corrected_fstring = re.sub(r'\{INDENT_L[1-4]\}', f'{{{target_indent}}}', raw_args)
            else:
                # Fallback: keep original if no target specified
                corrected_fstring = raw_args
            
            # Output complete function call
            f.write(f"replace_{line_num} = {function}({corrected_fstring})\n")
        
        # ========================================
        # PART 2: ALL FIND PATTERNS
        # ========================================
        f.write("\n\n# " + "=" * 80 + "\n")
        f.write("# FIND PATTERNS (CURRENT STATE)\n")
        f.write("# " + "=" * 80 + "\n\n")
        
        for stmt in all_terminal_statements:
            message = stmt['message']
            function = stmt['function']
            line_num = stmt['line_num']
            raw_args = stmt['raw_args']
            
            # Output complete function call with original indentation
            f.write(f"find_{line_num} = {function}({raw_args})\n")


def detect_tqdm_events(file_path: str) -> List[Dict[str, Any]]:
    """
    Detect tqdm-related events in the file.
    
    Searches for:
    - tqdm initialization (tqdm(...))
    - tqdm.close() calls
    - set_tqdm_mode(True/False) calls
    
    Args:
        file_path: Path to the Python file to analyze
        
    Returns:
        List of dictionaries with event information
    """
    tqdm_events = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Patterns to detect
    tqdm_init_pattern = re.compile(r'(\w+)\s*=\s*tqdm\(')  # variable = tqdm(...)
    tqdm_close_pattern = re.compile(r'(\w+)\.close\(\)')  # variable.close()
    set_tqdm_mode_pattern = re.compile(r'set_tqdm_mode\((True|False)\)')  # set_tqdm_mode(True/False)
    
    for line_num, line in enumerate(lines, 1):
        line_stripped = line.strip()
        
        # Skip comments and function definitions
        if line_stripped.startswith('#') or line_stripped.startswith('def '):
            continue
        
        # Check for tqdm initialization
        tqdm_init_match = tqdm_init_pattern.search(line)
        if tqdm_init_match:
            var_name = tqdm_init_match.group(1)
            # Extract description if present
            desc_match = re.search(r'desc\s*=\s*[f]?["\']([^"\']+)["\']', line)
            description = desc_match.group(1) if desc_match else "No description"
            
            tqdm_events.append({
                'line_num': line_num,
                'event_type': 'tqdm_init',
                'variable': var_name,
                'description': description,
                'full_line': line_stripped
            })
        
        # Check for tqdm.close()
        tqdm_close_match = tqdm_close_pattern.search(line)
        if tqdm_close_match:
            var_name = tqdm_close_match.group(1)
            tqdm_events.append({
                'line_num': line_num,
                'event_type': 'tqdm_close',
                'variable': var_name,
                'description': f"Close {var_name}",
                'full_line': line_stripped
            })
        
        # Check for set_tqdm_mode()
        set_mode_match = set_tqdm_mode_pattern.search(line)
        if set_mode_match:
            mode_value = set_mode_match.group(1)
            tqdm_events.append({
                'line_num': line_num,
                'event_type': 'set_tqdm_mode',
                'variable': None,
                'description': f"Set tqdm mode to {mode_value}",
                'mode': mode_value,
                'full_line': line_stripped
            })
    
    return tqdm_events


def generate_emoji_translated_report(organized_statements: Dict[str, List[Dict[str, Any]]], total_count: int, output_file: str, tqdm_events: List[Dict[str, Any]] = None) -> None:
    """
    Generate a markdown report with Unicode escapes translated to visible emojis.
    
    This creates a user-friendly version where all Unicode escape sequences like \U0001F4CA
    are converted to their actual emoji representations for easier reading.

    Args:
        organized_statements (dict): Statements organized by section
        total_count (int): Total number of statements found
        output_file (str): Path to output markdown file with emoji translations
        tqdm_events (list): Optional list of tqdm-related events detected in the file
    """
    # Count encoding issues across all statements
    total_encoding_issues = count_encoding_issues(organized_statements)

    # Calculate verbose vs standard statistics
    all_statements = []
    for statements in organized_statements.values():
        all_statements.extend(statements)
    
    verbose_statements = [stmt for stmt in all_statements if stmt["function"] in VERBOSE_FUNCTIONS]
    standard_statements = [stmt for stmt in all_statements if stmt["function"] not in VERBOSE_FUNCTIONS]

    output_path = Path(output_file)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("# Terminal Output Functions Analysis Report (Emoji Translated)\n\n")
        f.write("*Unicode escapes converted to visible emojis for enhanced readability*\n\n")
        f.write(f"**Total Statements Found:** {total_count}\n\n")
        
        f.write("## Verbose vs Standard Mode Breakdown\n\n")
        f.write(f"- **Standard Mode Statements:** {len(standard_statements)} (always visible)\n")
        f.write(f"- **Verbose Mode Statements:** {len(verbose_statements)} (only with --verbose/-v flag)\n")
        f.write(f"- **Verbose Reduction:** {len(verbose_statements)/total_count*100:.1f}% fewer messages in standard mode\n\n")
        
        f.write("**Function Type Distribution:**\n")
        f.write("- `terminal_user_section`: Section headers (always visible)\n")
        f.write("- `terminal_user_error/warning/critical`: Error messages (always visible)\n")
        f.write("- `terminal_user_status`: Status updates (VERBOSE only)\n\n")
        
        # Add tqdm tracking summary if events were detected
        if tqdm_events:
            f.write("## tqdm Progress Bar Tracking\n\n")
            f.write(f"**Total tqdm Events Found:** {len(tqdm_events)}\n\n")
            
            # Count event types
            init_events = [e for e in tqdm_events if e['event_type'] == 'tqdm_init']
            close_events = [e for e in tqdm_events if e['event_type'] == 'tqdm_close']
            mode_events = [e for e in tqdm_events if e['event_type'] == 'set_tqdm_mode']
            
            f.write(f"- 📊 **Progress Bar Initializations:** {len(init_events)}\n")
            f.write(f"- ⏹️ **Progress Bar Closes:** {len(close_events)}\n")
            f.write(f"- 🔧 **tqdm Mode Controls:** {len(mode_events)}\n\n")
            
            # List all progress bars
            if init_events:
                f.write("### Progress Bars Detected\n\n")
                f.write("| Line | Variable | Description | Pipeline Stage |\n")
                f.write("|------|----------|-------------|----------------|\n")
                
                for event in init_events:
                    # Find which section it's in
                    line_num = event['line_num']
                    section = "Unknown"
                    for section_name, (start_line, end_line) in SECTIONS.items():
                        if start_line <= line_num <= end_line:
                            section = section_name
                            break
                    
                    f.write(f"| {event['line_num']} | `{event['variable']}` | {event['description']} | {section} |\n")
                f.write("\n")
            
            # List mode controls
            if mode_events:
                f.write("### tqdm Mode Controls\n\n")
                f.write("| Line | Mode | Action |\n")
                f.write("|------|------|--------|\n")
                
                for event in mode_events:
                    mode_emoji = "✅ Enable" if event['mode'] == 'True' else "❌ Disable"
                    f.write(f"| {event['line_num']} | {mode_emoji} | {event['description']} |\n")
                f.write("\n")
        
        f.write("## Character Encoding Issues Found\n\n")
        f.write(f"**Total Encoding Issues:** {total_encoding_issues}\n\n")

        # Show encoding issues if any exist (with emoji translation)
        if total_encoding_issues > 0:
            f.write("| Line | Section | Function | Issue Type | Details | Message (Emoji Translated) |\n")
            f.write("|------|---------|----------|------------|---------|-----------------------------|\n")

            for section_name, statements in organized_statements.items():
                for stmt in statements:
                    if stmt.get("has_encoding_issues", False):
                        message = stmt["message"]
                        translated_message = translate_unicode_escapes_to_emojis(message)
                        
                        # Check for UTF-8 issues
                        problematic_chars = [char for char in message if char in ENCODING_ISSUE_CHARS]
                        
                        # Check for malformed Unicode escape sequences
                        malformed_unicode_matches = MALFORMED_UNICODE_PATTERN.findall(message)
                        
                        issue_type = []
                        issue_details = []
                        
                        if problematic_chars:
                            issue_type.append("UTF-8")
                            issue_details.append(f"chars: {', '.join(set(problematic_chars))}")
                        
                        if malformed_unicode_matches:
                            issue_type.append("Unicode Escape")
                            issue_details.append(f"sequences: {', '.join(set(malformed_unicode_matches))}")
                        
                        type_str = " + ".join(issue_type)
                        details_str = " | ".join(issue_details)
                        
                        f.write(f"| {stmt['line_num']} | {section_name} | {stmt['function']} | {type_str} | `{details_str}` | `{translated_message[:50]}...` |\n")

        # Sequential execution flow with emoji translation
        f.write("\n## Complete Sequential Execution Flow (With Emojis)\n\n")
        f.write("This shows all terminal output function calls with Unicode escapes converted to visible emojis.\n")
        f.write("Verbose outputs are marked with VERBOSE for identification.\n")
        if tqdm_events:
            f.write("**tqdm Progress Tracking:** 📊 = initialization, ⏹️ = close, 🔧 = mode control\n")
        f.write("\n")

        # Merge statements with tqdm events for chronological display
        all_items = []
        
        # Add all statements
        for statements in organized_statements.values():
            all_items.extend([{'type': 'statement', 'data': stmt} for stmt in statements])
        
        # Add tqdm events if provided
        if tqdm_events:
            for event in tqdm_events:
                all_items.append({'type': 'tqdm_event', 'data': event})
        
        # Sort by line number
        all_items.sort(key=lambda x: x['data']['line_num'])

        # Complete sequential output with emoji translation and tqdm events
        current_section = None
        for item in all_items:
            item_data = item['data']
            line_num = item_data["line_num"]
            
            # Determine which section this line belongs to
            statement_section = None
            for section_name, (start_line, end_line) in SECTIONS.items():
                if start_line <= line_num <= end_line:
                    statement_section = section_name
                    break

            if not statement_section:
                statement_section = "Other/Outside Ranges"

            # Insert section header if we've moved to a new section
            if statement_section != current_section:
                f.write(f"\n### 📍 {statement_section}\n\n")
                current_section = statement_section

            if item['type'] == 'tqdm_event':
                # Format tqdm event
                event = item_data
                if event['event_type'] == 'tqdm_init':
                    f.write(f"**Line {line_num}** 📊 **TQDM INIT**: `{event['variable']}` - \"{event['description']}\"\n")
                elif event['event_type'] == 'tqdm_close':
                    f.write(f"**Line {line_num}** ⏹️ **TQDM CLOSE**: `{event['variable']}`\n")
                elif event['event_type'] == 'set_tqdm_mode':
                    mode_emoji = "🔧✅" if event['mode'] == 'True' else "🔧❌"
                    f.write(f"**Line {line_num}** {mode_emoji} **TQDM MODE**: {event['description']}\n")
            else:
                # Format statement
                stmt = item_data
                verbose_indicator = " VERBOSE" if stmt["function"] in VERBOSE_FUNCTIONS else ""
                encoding_indicator = " 🔸" if stmt.get("has_encoding_issues", False) else ""
                translated_message = translate_unicode_escapes_to_emojis(stmt["message"])
                f.write(f"**Line {stmt['line_num']}** `{stmt['function']}`{verbose_indicator}: {translated_message}{encoding_indicator}\n")

        # Standard mode flow with emoji translation
        f.write("\n## Standard Mode Only (With Emojis)\n\n")
        f.write("This shows what users see when running WITHOUT the --verbose/-v flag, with emojis visible.\n")
        f.write("Only essential messages are displayed - all VERBOSE marked statements are filtered out.\n\n")

        # Filter out verbose statements and show standard mode flow with emojis
        standard_statements = [stmt for stmt in all_statements if stmt["function"] not in VERBOSE_FUNCTIONS]
        
        f.write(f"**Total Standard Mode Statements:** {len(standard_statements)} (filtered from {len(all_statements)} total)\n")
        f.write(f"**Verbose Statements Filtered:** {len(all_statements) - len(standard_statements)}\n\n")

        current_section = None
        for stmt in standard_statements:
            # Determine which section this line belongs to
            line_num = stmt["line_num"]
            statement_section = None

            for section_name, (start_line, end_line) in SECTIONS.items():
                if start_line <= line_num <= end_line:
                    statement_section = section_name
                    break

            if not statement_section:
                statement_section = "Other/Outside Ranges"

            # Insert section header if we've moved to a new section
            if statement_section != current_section:
                f.write(f"\n### 📍 {statement_section} (Standard Mode)\n\n")
                current_section = statement_section

            # Format encoding issues
            encoding_indicator = " 🔸" if stmt.get("has_encoding_issues", False) else ""

            # Translate Unicode escapes to emojis
            translated_message = translate_unicode_escapes_to_emojis(stmt["message"])

            # Write the statement with emoji translation
            f.write(f"**Line {stmt['line_num']}** `{stmt['function']}`: {translated_message}{encoding_indicator}\n")

        # Emoji translation demonstration section
        f.write("\n## Unicode Escape to Emoji Translation Examples\n\n")
        f.write("Here are examples of how Unicode escape sequences were translated:\n\n")
        f.write("| Original Unicode Escape | Translated Emoji | Description |\n")
        f.write("|-------------------------|------------------|-------------|\n")
        f.write("| `\\U0001F4CA` | 📊 | Bar chart |\n")
        f.write("| `\\U0001F680` | 🚀 | Rocket |\n")
        f.write("| `\\U0001F527` | 🔧 | Wrench |\n")
        f.write("| `\\U0001F4C4` | 📄 | Page facing up |\n")
        f.write("| `\\U0001F50D` | 🔍 | Magnifying glass tilted left |\n")
        f.write("| `\\U0000274C` | ❌ | Cross mark |\n")
        f.write("| `\\U000026A0\\U0000FE0F` | ⚠️ | Warning sign |\n")
        f.write("| `\\U00002705` | ✅ | Check mark button |\n")

        # If there were encoding issues, show fix suggestions
        if total_encoding_issues > 0:
            f.write("\n## Suggested Character Encoding Fixes\n\n")
            f.write("The following encoding issues were found and should be corrected in the source code:\n\n")
            
            f.write("### UTF-8 Encoding Issues\n\n")
            f.write("| Corrupted Display | Should Be | Unicode Escape | Emoji |\n")
            f.write("|-------------------|-----------|----------------|-------|\n")
            f.write("| `ð` | Magnifying glass | `\\U0001F50D` | 🔍 |\n")
            f.write("| Corrupted bar chart | Bar chart | `\\U0001F4CA` | 📊 |\n")
            f.write("| Corrupted cross | Cross mark | `\\U0000274C` | ❌ |\n")
            f.write("| Corrupted rocket | Rocket | `\\U0001F680` | 🚀 |\n")
            f.write("| Corrupted wrench | Wrench | `\\U0001F527` | 🔧 |\n")


def generate_markdown_report(organized_statements: Dict[str, List[Dict[str, Any]]], total_count: int, output_file: str) -> None:
    """
    Generate a markdown report of the both_xxx and terminal_user_xxx statements.
    
    Enhanced version: Shows both complete sequential flow with verbose marking AND 
    standard mode flow (what users see without --verbose flag).

    Args:
        organized_statements (dict): Statements organized by section
        total_count (int): Total number of statements found
        output_file (str): Path to output markdown file
    """
    # Count encoding issues across all statements
    total_encoding_issues = count_encoding_issues(organized_statements)

    # Calculate verbose vs standard statistics
    all_statements = []
    for statements in organized_statements.values():
        all_statements.extend(statements)
    
    verbose_statements = [stmt for stmt in all_statements if stmt["function"] in VERBOSE_FUNCTIONS]
    standard_statements = [stmt for stmt in all_statements if stmt["function"] not in VERBOSE_FUNCTIONS]

    output_path = Path(output_file)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("# Terminal Output Functions Analysis Report\n\n")
        f.write("*Tracking both legacy both_xxx and new terminal_user_xxx functions*\n\n")
        f.write(f"**Total Statements Found:** {total_count}\n\n")
        
        f.write("## Verbose vs Standard Mode Breakdown\n\n")
        f.write(f"- **Standard Mode Statements:** {len(standard_statements)} (always visible)\n")
        f.write(f"- **Verbose Mode Statements:** {len(verbose_statements)} (only with --verbose/-v flag)\n")
        f.write(f"- **Verbose Reduction:** {len(verbose_statements)/total_count*100:.1f}% fewer messages in standard mode\n\n")
        
        f.write("**Function Type Distribution:**\n")
        f.write("- `terminal_user_section`: Section headers (always visible)\n")
        f.write("- `terminal_user_error/warning/critical`: Error messages (always visible)\n")
        f.write("- `terminal_user_status`: Status updates (VERBOSE only)\n\n")
        
        f.write("## Character Encoding Issues Found\n\n")
        f.write(f"**Total Encoding Issues:** {total_encoding_issues}\n\n")

        # Show encoding issues if any exist
        if total_encoding_issues > 0:
            f.write("| Line | Section | Function | Issue Type | Details | Message |\n")
            f.write("|------|---------|----------|------------|---------|----------|\n")

            for section_name, statements in organized_statements.items():
                for stmt in statements:
                    if stmt.get("has_encoding_issues", False):
                        message = stmt["message"]
                        
                        # Check for UTF-8 issues
                        problematic_chars = [char for char in message if char in ENCODING_ISSUE_CHARS]
                        
                        # Check for malformed Unicode escape sequences
                        malformed_unicode_matches = MALFORMED_UNICODE_PATTERN.findall(message)
                        
                        issue_type = []
                        issue_details = []
                        
                        if problematic_chars:
                            issue_type.append("UTF-8")
                            issue_details.append(f"chars: {', '.join(set(problematic_chars))}")
                        
                        if malformed_unicode_matches:
                            issue_type.append("Unicode Escape")
                            issue_details.append(f"sequences: {', '.join(set(malformed_unicode_matches))}")
                        
                        type_str = " + ".join(issue_type)
                        details_str = " | ".join(issue_details)
                        
                        f.write(f"| {stmt['line_num']} | {section_name} | {stmt['function']} | {type_str} | `{details_str}` | `{message[:50]}...` |\n")

        # Sequential execution flow - complete output with verbose marking
        f.write("\n## Complete Sequential Execution Flow\n\n")
        f.write("This shows all terminal output function calls in the order they would appear during script execution.\n")
        f.write("Verbose outputs (high-frequency status updates) are marked with VERBOSE for easy identification.\n\n")

        # Collect all statements and sort by line number
        all_statements = []
        for statements in organized_statements.values():
            all_statements.extend(statements)
        all_statements.sort(key=lambda x: x["line_num"])

        # Complete sequential output with verbose marking and section headers
        current_section = None
        for stmt in all_statements:
            # Determine which section this line belongs to
            line_num = stmt["line_num"]
            statement_section = None

            for section_name, (start_line, end_line) in SECTIONS.items():
                if start_line <= line_num <= end_line:
                    statement_section = section_name
                    break

            if not statement_section:
                statement_section = "Other/Outside Ranges"

            # Insert section header if we've moved to a new section
            if statement_section != current_section:
                f.write(f"\n### 📍 {statement_section}\n\n")
                current_section = statement_section

            # Mark verbose outputs for identification
            verbose_indicator = " VERBOSE" if stmt["function"] in VERBOSE_FUNCTIONS else ""
            
            # Format encoding issues
            encoding_indicator = " 🔸" if stmt.get("has_encoding_issues", False) else ""

            # Write the statement with verbose marking (single output per statement)
            f.write(f"**Line {stmt['line_num']}** `{stmt['function']}`{verbose_indicator}: {stmt['message']}{encoding_indicator}\n")

        # Standard mode only flow - filter out verbose statements
        f.write("\n## Standard Mode Only (VERBOSE_MODE = False)\n\n")
        f.write("This shows what users see when running WITHOUT the --verbose/-v flag.\n")
        f.write("Only essential messages are displayed - all VERBOSE marked statements are filtered out.\n\n")

        # Filter out verbose statements and show standard mode flow
        standard_statements = [stmt for stmt in all_statements if stmt["function"] not in VERBOSE_FUNCTIONS]
        
        f.write(f"**Total Standard Mode Statements:** {len(standard_statements)} (filtered from {len(all_statements)} total)\n")
        f.write(f"**Verbose Statements Filtered:** {len(all_statements) - len(standard_statements)}\n\n")

        current_section = None
        for stmt in standard_statements:
            # Determine which section this line belongs to
            line_num = stmt["line_num"]
            statement_section = None

            for section_name, (start_line, end_line) in SECTIONS.items():
                if start_line <= line_num <= end_line:
                    statement_section = section_name
                    break

            if not statement_section:
                statement_section = "Other/Outside Ranges"

            # Insert section header if we've moved to a new section
            if statement_section != current_section:
                f.write(f"\n### 📍 {statement_section} (Standard Mode)\n\n")
                current_section = statement_section

            # Format encoding issues
            encoding_indicator = " 🔸" if stmt.get("has_encoding_issues", False) else ""

            # Write the statement without verbose marking (standard mode view)
            f.write(f"**Line {stmt['line_num']}** `{stmt['function']}`: {stmt['message']}{encoding_indicator}\n")

        # Suggested fixes section (only if encoding issues exist)
        if total_encoding_issues > 0:
            f.write("\n## Suggested Character Encoding Fixes\n\n")
            
            f.write("### UTF-8 Encoding Issues\n\n")
            f.write("Common replacements needed:\n\n")
            f.write("| Encoded Character | Correct Character | Unicode Description |\n")
            f.write("|-------------------|-------------------|---------------------|\n")
            f.write("| `ð` | U+1F50D | Magnifying glass |\n")
            f.write('| `ðŸ"Š` | U+1F4CA | Bar chart |\n')
            f.write("| `âŒ` | U+274C | Cross mark |\n")
            f.write("| `â ` | U+23F1+FE0F | Stopwatch |\n")
            f.write("| `âš ` | U+26A0+FE0F | Warning sign |\n")
            f.write("| `ðŸŽ¯` | U+1F3AF | Direct hit |\n")
            f.write('| `ðŸ"§` | U+1F527 | Wrench |\n')
            f.write("| `ðŸš€` | U+1F680 | Rocket |\n")
            f.write('| `ðŸ"` | U+1F4CB | Clipboard |\n')
            
            f.write("\n### Malformed Unicode Escape Sequences\n\n")
            f.write("Common malformed patterns (10 hex digits instead of 8):\n\n")
            f.write("| Malformed Sequence | Correct Sequence | Emoji | Description |\n")
            f.write("|--------------------|------------------|-------|-------------|\n")
            f.write("| `\\U00001F6800` | `\\U0001F680` | 🚀 | Rocket |\n")
            f.write("| `\\U0001F4C1A` | `\\U0001F4C1` | 📁 | Folder |\n")
            f.write("| `\\U0001F41B1` | `\\U0001F41B` | 🐛 | Bug |\n")
            f.write("| `\\U0001F527A` | `\\U0001F527` | 🔧 | Wrench |\n")
            f.write("| `\\U0001F4E60` | `\\U0001F4E6` | 📦 | Package |\n")

            f.write("\n## Next Steps\n\n")
            f.write("1. Review encoding issues identified above\n")
            f.write("2. Fix malformed Unicode escape sequences (remove extra digits)\n")
            f.write("3. Replace UTF-8 corrupted characters with proper Unicode escapes\n")
            f.write("4. Test fixes to ensure proper emoji display\n")
            f.write("5. Validate no functional impact from character changes\n")
    """
    Generate a markdown report of the both_xxx and terminal_user_xxx statements.
    
    Enhanced version: Shows both complete sequential flow with verbose marking AND 
    standard mode flow (what users see without --verbose flag).

    Args:
        organized_statements (dict): Statements organized by section
        total_count (int): Total number of statements found
        output_file (str): Path to output markdown file
    """
    # Count encoding issues across all statements
    total_encoding_issues = count_encoding_issues(organized_statements)

    # Calculate verbose vs standard statistics
    all_statements = []
    for statements in organized_statements.values():
        all_statements.extend(statements)
    
    verbose_statements = [stmt for stmt in all_statements if stmt["function"] in VERBOSE_FUNCTIONS]
    standard_statements = [stmt for stmt in all_statements if stmt["function"] not in VERBOSE_FUNCTIONS]

    output_path = Path(output_file)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("# Terminal Output Functions Analysis Report\n\n")
        f.write("*Tracking both legacy both_xxx and new terminal_user_xxx functions*\n\n")
        f.write(f"**Total Statements Found:** {total_count}\n\n")
        
        f.write("## Verbose vs Standard Mode Breakdown\n\n")
        f.write(f"- **Standard Mode Statements:** {len(standard_statements)} (always visible)\n")
        f.write(f"- **Verbose Mode Statements:** {len(verbose_statements)} (only with --verbose/-v flag)\n")
        f.write(f"- **Verbose Reduction:** {len(verbose_statements)/total_count*100:.1f}% fewer messages in standard mode\n\n")
        
        f.write("**Function Type Distribution:**\n")
        f.write("- `terminal_user_section`: Section headers (always visible)\n")
        f.write("- `terminal_user_error/warning/critical`: Error messages (always visible)\n")
        f.write("- `terminal_user_status`: Status updates (VERBOSE only)\n\n")
        
        f.write("## Character Encoding Issues Found\n\n")
        f.write(f"**Total Encoding Issues:** {total_encoding_issues}\n\n")

        # Show encoding issues if any exist
        if total_encoding_issues > 0:
            f.write("| Line | Section | Function | Issue Type | Details | Message |\n")
            f.write("|------|---------|----------|------------|---------|----------|\n")

            for section_name, statements in organized_statements.items():
                for stmt in statements:
                    if stmt.get("has_encoding_issues", False):
                        message = stmt["message"]
                        
                        # Check for UTF-8 issues
                        problematic_chars = [char for char in message if char in ENCODING_ISSUE_CHARS]
                        
                        # Check for malformed Unicode escape sequences
                        malformed_unicode_matches = MALFORMED_UNICODE_PATTERN.findall(message)
                        
                        issue_type = []
                        issue_details = []
                        
                        if problematic_chars:
                            issue_type.append("UTF-8")
                            issue_details.append(f"chars: {', '.join(set(problematic_chars))}")
                        
                        if malformed_unicode_matches:
                            issue_type.append("Unicode Escape")
                            issue_details.append(f"sequences: {', '.join(set(malformed_unicode_matches))}")
                        
                        type_str = " + ".join(issue_type)
                        details_str = " | ".join(issue_details)
                        
                        f.write(f"| {stmt['line_num']} | {section_name} | {stmt['function']} | {type_str} | `{details_str}` | `{message[:50]}...` |\n")

        # Sequential execution flow - complete output with verbose marking
        f.write("\n## Complete Sequential Execution Flow\n\n")
        f.write("This shows all terminal output function calls in the order they would appear during script execution.\n")
        f.write("Verbose outputs (high-frequency status updates) are marked with VERBOSE for easy identification.\n\n")

        # Collect all statements and sort by line number
        all_statements = []
        for statements in organized_statements.values():
            all_statements.extend(statements)
        all_statements.sort(key=lambda x: x["line_num"])

        # Complete sequential output with verbose marking and section headers
        current_section = None
        for stmt in all_statements:
            # Determine which section this line belongs to
            line_num = stmt["line_num"]
            statement_section = None

            for section_name, (start_line, end_line) in SECTIONS.items():
                if start_line <= line_num <= end_line:
                    statement_section = section_name
                    break

            if not statement_section:
                statement_section = "Other/Outside Ranges"

            # Insert section header if we've moved to a new section
            if statement_section != current_section:
                f.write(f"\n### 📍 {statement_section}\n\n")
                current_section = statement_section

            # Mark verbose outputs for identification
            verbose_indicator = " VERBOSE" if stmt["function"] in VERBOSE_FUNCTIONS else ""
            
            # Format encoding issues
            encoding_indicator = " 🔸" if stmt.get("has_encoding_issues", False) else ""

            # Write the statement with verbose marking (single output per statement)
            f.write(f"**Line {stmt['line_num']}** `{stmt['function']}`{verbose_indicator}: {stmt['message']}{encoding_indicator}\n")

        # Standard mode only flow - filter out verbose statements
        f.write("\n## Standard Mode Only (VERBOSE_MODE = False)\n\n")
        f.write("This shows what users see when running WITHOUT the --verbose/-v flag.\n")
        f.write("Only essential messages are displayed - all VERBOSE marked statements are filtered out.\n\n")

        # Filter out verbose statements and show standard mode flow
        standard_statements = [stmt for stmt in all_statements if stmt["function"] not in VERBOSE_FUNCTIONS]
        
        f.write(f"**Total Standard Mode Statements:** {len(standard_statements)} (filtered from {len(all_statements)} total)\n")
        f.write(f"**Verbose Statements Filtered:** {len(all_statements) - len(standard_statements)}\n\n")

        current_section = None
        for stmt in standard_statements:
            # Determine which section this line belongs to
            line_num = stmt["line_num"]
            statement_section = None

            for section_name, (start_line, end_line) in SECTIONS.items():
                if start_line <= line_num <= end_line:
                    statement_section = section_name
                    break

            if not statement_section:
                statement_section = "Other/Outside Ranges"

            # Insert section header if we've moved to a new section
            if statement_section != current_section:
                f.write(f"\n### 📍 {statement_section} (Standard Mode)\n\n")
                current_section = statement_section

            # Format encoding issues
            encoding_indicator = " 🔸" if stmt.get("has_encoding_issues", False) else ""

            # Write the statement without verbose marking (standard mode view)
            f.write(f"**Line {stmt['line_num']}** `{stmt['function']}`: {stmt['message']}{encoding_indicator}\n")

        # Suggested fixes section (only if encoding issues exist)
        if total_encoding_issues > 0:
            f.write("\n## Suggested Character Encoding Fixes\n\n")
            
            f.write("### UTF-8 Encoding Issues\n\n")
            f.write("Common replacements needed:\n\n")
            f.write("| Encoded Character | Correct Character | Unicode Description |\n")
            f.write("|-------------------|-------------------|---------------------|\n")
            f.write("| `ð` | U+1F50D | Magnifying glass |\n")
            f.write('| `ðŸ"Š` | U+1F4CA | Bar chart |\n')
            f.write("| `âŒ` | U+274C | Cross mark |\n")
            f.write("| `â ` | U+23F1+FE0F | Stopwatch |\n")
            f.write("| `âš ` | U+26A0+FE0F | Warning sign |\n")
            f.write("| `ðŸŽ¯` | U+1F3AF | Direct hit |\n")
            f.write('| `ðŸ"§` | U+1F527 | Wrench |\n')
            f.write("| `ðŸš€` | U+1F680 | Rocket |\n")
            f.write('| `ðŸ"` | U+1F4CB | Clipboard |\n')
            
            f.write("\n### Malformed Unicode Escape Sequences\n\n")
            f.write("Common malformed patterns (10 hex digits instead of 8):\n\n")
            f.write("| Malformed Sequence | Correct Sequence | Emoji | Description |\n")
            f.write("|--------------------|------------------|-------|-------------|\n")
            f.write("| `\\U00001F6800` | `\\U0001F680` | 🚀 | Rocket |\n")
            f.write("| `\\U0001F4C1A` | `\\U0001F4C1` | 📁 | Folder |\n")
            f.write("| `\\U0001F41B1` | `\\U0001F41B` | 🐛 | Bug |\n")
            f.write("| `\\U0001F527A` | `\\U0001F527` | 🔧 | Wrench |\n")
            f.write("| `\\U0001F4E60` | `\\U0001F4E6` | 📦 | Package |\n")

            f.write("\n## Next Steps\n\n")
            f.write("1. Review encoding issues identified above\n")
            f.write("2. Fix malformed Unicode escape sequences (remove extra digits)\n")
            f.write("3. Replace UTF-8 corrupted characters with proper Unicode escapes\n")
            f.write("4. Test fixes to ensure proper emoji display\n")
            f.write("5. Validate no functional impact from character changes\n")


def main() -> None:
    """Run the terminal output functions analysis (both_xxx and terminal_user_xxx)."""
    # Use wildcard pattern to find the main script regardless of version
    import glob
    input_files = glob.glob("/Users/jmi/Tesseract-Local-mpluto/TessIPA/Tesseract_Master_IPA_Train_v*.py")
    
    if not input_files:
        print("Error: No Tesseract_Master_IPA_Train_v*.py files found!")
        return
    
    input_file = input_files[0]  # Take the first match
    output_file = "both_statements_analysis.md"
    emoji_output_file = "both_statements_analysis_with_emojis.md"

    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found!")
        return

    print(f"Analyzing terminal output functions in {input_file}...")
    print("   - Searching for both_xxx functions (legacy)")
    print("   - Searching for terminal_user_xxx functions (new)")
    print("   - Detecting tqdm progress bar events")

    try:
        organized_statements, total_count = analyze_both_statements(input_file)
        
        # Detect tqdm events
        tqdm_events = detect_tqdm_events(input_file)
        print(f"   - Found {len(tqdm_events)} tqdm-related events")
        
        # Generate original markdown report (Unicode escapes preserved)
        generate_markdown_report(organized_statements, total_count, output_file)
        
        # Generate emoji-translated markdown report with tqdm tracking
        generate_emoji_translated_report(organized_statements, total_count, emoji_output_file, tqdm_events)
        
        # Generate Python replacements file for systematic indentation fixes
        python_replacements_file = "both_statements_analysis_find_and_replace.py"
        generate_python_replacements_report(organized_statements, python_replacements_file)

        print("Analysis complete!")
        print(f"Found {total_count} terminal output function calls")
        print(f"Original report generated: {output_file}")
        print(f"Emoji-translated report generated: {emoji_output_file}")
        print(f"Python replacements generated: {python_replacements_file}")

        # Count encoding issues using pre-computed flag
        encoding_issues = count_encoding_issues(organized_statements)
        print(f"Character encoding issues found: {encoding_issues}")

        # Breakdown by function type
        old_both_count = sum(1 for statements in organized_statements.values()
                            for stmt in statements
                            if stmt['function'].startswith('both_'))
        new_terminal_count = sum(1 for statements in organized_statements.values()
                                for stmt in statements
                                if stmt['function'].startswith('terminal_user_'))
        
        if old_both_count > 0:
            print(f"Found {old_both_count} legacy both_xxx calls that may need renaming")
        if new_terminal_count > 0:
            print(f"Found {new_terminal_count} new terminal_user_xxx calls")

        if encoding_issues > 0:
            print("Review both markdown reports for detailed analysis and suggested fixes")
            print("The emoji-translated report shows how messages will appear to users")
        else:
            print("No character encoding issues detected!")

    except PermissionError:
        print(f"Error: Permission denied accessing '{input_file}'!")
    except UnicodeDecodeError:
        print(f"Error: Unable to decode '{input_file}' as UTF-8. File may be binary or use different encoding.")
    except ValueError as e:
        print(f"Error: Invalid file content: {e}")
    except OSError as e:
        print(f"Error: Unable to read '{input_file}': {e}")
    except Exception as e:
        print(f"Unexpected error during analysis: {e}")


if __name__ == "__main__":
    main()