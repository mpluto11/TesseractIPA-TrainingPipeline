#!/usr/bin/env python3
"""
Fix indentation hierarchy in both_statements_analysis_find_and_replace.py

This script analyzes the replace patterns and ensures they have proper
nested indentation based on:
1. Message type (section, status, error, warning)
2. Message context (top-level, sub-item, detail)
3. Logical hierarchy

Indentation Rules:
- INDENT_L1: Top-level sections (terminal_user_section)
- INDENT_L2: Major operations, main status messages under sections
- INDENT_L3: Details, sub-operations, file operations
- INDENT_L4: Fine details, nested information
"""

import re
from typing import List, Tuple

def analyze_message_level(line_num: int, func_type: str, message: str, 
                          prev_func: str = None, prev_level: str = None) -> str:
    """
    Determine the appropriate indentation level for a message.
    
    Args:
        line_num: Line number in source file
        func_type: terminal_user_section, status, error, warning, success
        message: The actual message content
        prev_func: Previous function type
        prev_level: Previous indentation level
    
    Returns:
        Recommended INDENT_Lx value
    """
    # Section headers are always L1
    if func_type == 'section':
        return 'INDENT_L1'
    
    # Analyze message content for hierarchy clues
    msg_lower = message.lower()
    
    # L4: Very detailed/nested information
    if any(indicator in msg_lower for indicator in [
        'breakdown:', '- total', '- unique', '- dropped', 
        '├─', '└─', 'debug mode', 'rolling logs',
        'all log files created', 'all fonts'
    ]):
        return 'INDENT_L4'
    
    # L3: Details, file operations, sub-status
    if any(indicator in msg_lower for indicator in [
        'scanning', 'found config', 'found training', 'removed',
        'created:', 'loading', 'processing', 'generated',
        'output:', 'cache', 'log active', 'archived',
        'ensuring', 'script location', 'working directory',
        'available fonts', 'session start', 'command:',
        'execution time:', 'failed command:', 'error context:',
        'timestamp:', 'main log:', 'iteration log:',
        '━━━', 'active modes:', 'mode detection:',
        'simplified', 'filtering', 'dropped', 'overall'
    ]):
        return 'INDENT_L3'
    
    # L2: Main operations, major status, errors/warnings at top level
    if func_type in ['error', 'warning']:
        # Top-level errors/warnings
        if any(indicator in msg_lower for indicator in [
            'failed', 'error', 'could not', 'not found',
            'incomplete', 'invalid', 'missing'
        ]):
            return 'INDENT_L2'
    
    # L2: Main status messages
    if any(indicator in msg_lower for indicator in [
        'cleaning', 'about to execute', 'use this checkpoint',
        'proceeding', 'skipping', 'reset mode', 'checkpoint:',
        'training started', 'setting up', 'check disk'
    ]):
        return 'INDENT_L2'
    
    # Default: L3 for most status messages (details)
    return 'INDENT_L3'


def fix_replace_pattern_indentation(line: str, line_num: int, 
                                     context: dict) -> Tuple[str, dict]:
    """
    Fix indentation in a replace pattern line.
    
    Args:
        line: The line to fix
        line_num: Line number for context
        context: Dictionary tracking context (prev_func, prev_level, etc.)
    
    Returns:
        Tuple of (fixed_line, updated_context)
    """
    # Match replace_XXXX = terminal_user_xxx(f"{INDENT_Lx}...")
    pattern = r'^(replace_\d+\s*=\s*)(terminal_user_(section|status|error|warning|success|info))\(f"(\{INDENT_L\d\})(.*?)("\).*?)$'
    match = re.match(pattern, line)
    
    if not match:
        return line, context
    
    prefix = match.group(1)
    func_call = match.group(2)
    func_type = match.group(3)
    current_indent = match.group(4)
    message = match.group(5)
    suffix = match.group(6)
    
    # Determine correct indentation level
    recommended_indent = analyze_message_level(
        line_num, 
        func_type, 
        message,
        context.get('prev_func'),
        context.get('prev_level')
    )
    
    # Update context
    context['prev_func'] = func_type
    context['prev_level'] = recommended_indent
    
    # If indentation is already correct, return unchanged
    if current_indent == '{' + recommended_indent + '}':
        return line, context
    
    # Build fixed line
    fixed_line = f"{prefix}{func_call}(f\"{{{recommended_indent}}}{message}{suffix}\n"
    
    return fixed_line, context


def process_file(input_file: str, output_file: str):
    """Process the file and fix indentation in replace patterns."""
    
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    fixed_lines = []
    context = {}
    changes_made = 0
    in_replace_section = False
    
    for i, line in enumerate(lines, 1):
        # Track when we're in the REPLACE section
        if '# REPLACE PATTERNS (CORRECTED INDENTATION)' in line:
            in_replace_section = True
        elif '# FIND PATTERNS (CURRENT STATE)' in line:
            in_replace_section = False
        
        # Only process replace patterns
        if in_replace_section and line.strip().startswith('replace_'):
            original_line = line
            fixed_line, context = fix_replace_pattern_indentation(line, i, context)
            
            if fixed_line != original_line:
                changes_made += 1
                print(f"Line {i}: Fixed indentation")
                print(f"  Before: {original_line.strip()[:100]}...")
                print(f"  After:  {fixed_line.strip()[:100]}...")
            
            fixed_lines.append(fixed_line)
        else:
            # Keep other lines unchanged
            fixed_lines.append(line)
            
            # Reset context when hitting section markers
            if line.startswith('#') and 'PATTERNS' in line:
                context = {}
    
    # Write fixed content
    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(fixed_lines)
    
    print(f"\n✅ Processing complete!")
    print(f"   Changes made: {changes_made}")
    print(f"   Output file: {output_file}")


if __name__ == "__main__":
    input_file = "both_statements_analysis_find_and_replace.py"
    output_file = "both_statements_analysis_find_and_replace.py"  # Overwrite
    
    # Create backup first
    import shutil
    from datetime import datetime
    
    backup_file = f"{input_file}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy(input_file, backup_file)
    print(f"📁 Backup created: {backup_file}")
    
    process_file(input_file, output_file)
