#!/usr/bin/env python3
"""
Logging Statement Extractor

A focused tool to extract logging statements from Python files and generate 
a report showing what each logging call outputs, organized by code sections.

Purpose: Simple extraction and reporting without complex analysis.
"""

import os
import re
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Optional


class LoggingStatementExtractor:
    """Extract and organize logging statements from Python files."""
    
    def __init__(self):
        # Logging function patterns
        self.patterns = {
            'file_logger': re.compile(r'\bfile_logger\.(\w+)\('),
            'iteration_logger': re.compile(r'\biteration_logger\.(\w+)\('),
            'logging': re.compile(r'\blogging\.(\w+)\('),
            'log_detailed_error': re.compile(r'\blog_detailed_error\('),
            'log_subprocess_execution': re.compile(r'\blog_subprocess_execution\(')
        }
        
        # Section name mappings (fixed typos)
        self.section_mappings = {
            "logging infrastructure & config": "LOGGING & INFRASTRUCTURE",
            "dependency checks & validation": "DEPENDENCY VALIDATION", 
            "network architecture": "NETWORK ARCHITECTURE CONFIGURATIONS",
            "character_processing": "CHARACTER PROCESSING FUNCTIONS",
            "glyph cache": "GLYPH CACHE FUNCTIONS",
            "tiff rendering & box generation": "TIF RENDERING & BOX DRAWING",
            "unicharset generation": "UNICHARSET GENERATION",
            "LSTMF processing": "LSTMF PROCESSING",
            "proto model creation": "PROTO MODEL & TRAINING SETUP",
            "diagnostics & testing": "DIAGNOSTICS & TESTING",
            "training environment setup": "TRAINING & ENVIRONMENT SETUP",
            "training execution & monitoring": "TRAINING EXECUTION & MONITORING",
            "training orchestration & fallback": "TRAINING ORCHESTRATION & FALLBACK",
            "final model creation": "END TRAINING & CREATE MODEL"
        }
    
    def detect_sections(self, file_path: str) -> Dict[str, Tuple[int, int]]:
        """
        Detect section boundaries by finding 'end of' comments.
        
        Returns:
            Dictionary mapping section names to (start_line, end_line) tuples
        """
        sections = {}
        
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # Find section end markers
        end_pattern = re.compile(r'^\s*#\s*[Ee]nd\s+of\s+(.+?)(?:\s+module|\s+section)?\s*$', re.IGNORECASE)
        section_ends = []
        
        for line_num, line in enumerate(lines, 1):
            match = end_pattern.search(line)
            if match:
                section_desc = match.group(1).strip()
                section_ends.append((line_num, section_desc))
        
        # Map to standardized names and create boundaries
        previous_end = 0
        for end_line, section_desc in section_ends:
            normalized_section = self._normalize_section_name(section_desc)
            
            if normalized_section:
                start_line = previous_end + 1
                sections[normalized_section] = (start_line, end_line)
                previous_end = end_line
        
        return sections
    
    def _normalize_section_name(self, section_desc: str) -> Optional[str]:
        """Map section description to standardized name using exact matching."""
        section_lower = section_desc.lower()
        
        # Use exact key matching to avoid substring conflicts
        for key, standardized_name in self.section_mappings.items():
            if key == section_lower:
                return standardized_name
        
        # Fallback to partial matching for flexibility
        for key, standardized_name in self.section_mappings.items():
            if key in section_lower:
                return standardized_name
        
        return None
    
    def _find_section_for_line(self, line_num: int, sections: Dict[str, Tuple[int, int]]) -> str:
        """Find which section a line belongs to."""
        for section_name, (start_line, end_line) in sections.items():
            if start_line <= line_num <= end_line:
                return section_name
        return "Other/Outside Ranges"
    
    def _extract_message_from_args(self, raw_args: str) -> Tuple[str, str]:
        """Extract readable message content from function arguments."""
        raw_args = raw_args.strip()
        
        if not raw_args:
            return "(empty)", "empty"
        
        # Handle formatted strings: "message format", arg1, arg2
        if raw_args.startswith('"') and '", ' in raw_args:
            quote_end = raw_args.find('", ')
            if quote_end > 0:
                return raw_args[1:quote_end], "formatted_string"
        
        # Simple quoted strings
        if ((raw_args.startswith('"') and raw_args.endswith('"')) or 
            (raw_args.startswith("'") and raw_args.endswith("'"))):
            return raw_args[1:-1], "string"
        
        # F-strings
        if raw_args.startswith(('f"', "f'")):
            quote_char = raw_args[1]
            if raw_args.endswith(quote_char):
                return raw_args[2:-1], "f-string"
        
        # String concatenation or variables
        if "+" in raw_args and ('"' in raw_args or "'" in raw_args):
            return raw_args, "concatenation"
        
        return raw_args, "variable/expression"
    
    def _parse_function_args(self, line: str, match_obj, line_num: int, all_lines: List[str]) -> str:
        """Parse function arguments, handling multi-line calls."""
        start_paren = match_obj.end() - 1
        paren_count = 1
        pos = start_paren + 1
        content = line
        lines_read = 0
        
        # Find closing parenthesis
        while pos < len(content) and paren_count > 0:
            if content[pos] == '(':
                paren_count += 1
            elif content[pos] == ')':
                paren_count -= 1
            pos += 1
        
        # Handle multi-line function calls
        while paren_count > 0 and line_num + lines_read < len(all_lines):
            lines_read += 1
            next_line_idx = line_num + lines_read - 1
            if next_line_idx >= len(all_lines):
                break
                
            content += " " + all_lines[next_line_idx].strip()
            
            while pos < len(content) and paren_count > 0:
                if content[pos] == '(':
                    paren_count += 1
                elif content[pos] == ')':
                    paren_count -= 1
                pos += 1
            
            if lines_read > 5:  # Safety limit
                break
        
        # Extract arguments
        if paren_count == 0:
            return content[start_paren + 1:pos - 1].strip()
        else:
            return content[start_paren + 1:].strip()
    
    def extract_statements(self, file_path: str) -> Tuple[List[Dict], Dict[str, Tuple[int, int]]]:
        """
        Extract all logging statements from the file.
        
        Returns:
            Tuple of (statements list, sections dict)
        """
        sections = self.detect_sections(file_path)
        
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        statements = []
        
        for line_num, line in enumerate(lines, 1):
            # Skip comments and function definitions
            stripped = line.strip()
            if stripped.startswith("#") or "def " in stripped:
                continue
            
            # Check each logging pattern
            for logger_type, pattern in self.patterns.items():
                for match in pattern.finditer(line):
                    # Determine function details
                    if logger_type in ['log_detailed_error', 'log_subprocess_execution']:
                        func_name = logger_type
                        log_level = "custom"
                    else:
                        method = match.group(1) if match.groups() else "unknown"
                        func_name = f"{logger_type}.{method}" if logger_type != "logging" else f"logging.{method}"
                        log_level = method
                    
                    # Extract arguments and build complete call
                    raw_args = self._parse_function_args(line, match, line_num, lines)
                    message, msg_type = self._extract_message_from_args(raw_args)
                    
                    # Find section
                    section = self._find_section_for_line(line_num, sections)
                    
                    # Build complete logging call by reconstructing from function name and args
                    full_call = f"{func_name}({raw_args})"
                    
                    statements.append({
                        "line_num": line_num,
                        "section": section,
                        "function": func_name,
                        "logger_type": logger_type,
                        "log_level": log_level,
                        "message": message,
                        "message_type": msg_type,
                        "full_call": full_call,
                        "raw_args": raw_args,
                    })
        
        return statements, sections


class LoggingReportGenerator:
    """Generate markdown reports from extracted logging statements."""
    
    def generate_report(self, statements: List[Dict], sections: Dict[str, Tuple[int, int]], output_file: str) -> None:
        """Generate a comprehensive logging statements report."""
        
        # Calculate statistics
        total_count = len(statements)
        logger_counts: Dict[str, int] = {}
        
        for stmt in statements:
            logger_type = stmt["logger_type"]
            logger_counts[logger_type] = logger_counts.get(logger_type, 0) + 1
        
        # Generate report
        output_path = Path(output_file)
        with output_path.open("w", encoding="utf-8") as f:
            self._write_header(f, total_count)
            self._write_logger_summary(f, logger_counts, total_count)
            self._write_statements_table(f, statements)
            self._write_sequential_flow(f, statements)
            self._write_section_summary(f, sections)
    
    def _write_header(self, f, total_count: int) -> None:
        """Write report header."""
        f.write("# Logging Statements Report\n\n")
        f.write("*Extraction of all logging function calls and their output messages*\n\n")
        f.write(f"**Total Logging Statements Found:** {total_count}\n\n")
    
    def _write_logger_summary(self, f, logger_counts: Dict[str, int], total_count: int) -> None:
        """Write logger usage summary."""
        f.write("## Logger Usage Summary\n\n")
        f.write("| Logger Type | Count | Percentage |\n")
        f.write("|-------------|-------|------------|\n")
        
        for logger_type, count in sorted(logger_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_count) * 100 if total_count > 0 else 0
            f.write(f"| `{logger_type}` | {count} | {percentage:.1f}% |\n")
    
    def _write_statements_table(self, f, statements: List[Dict]) -> None:
        """Write complete statements table."""
        f.write("\n## Complete Logging Statements Table\n\n")
        f.write("| Line | Section | Logger | Level | Message | Full Call | Raw Args |\n")
        f.write("|------|---------|--------|-------|---------|-----------|----------|\n")
        
        for stmt in sorted(statements, key=lambda x: x["line_num"]):
            f.write(f"| {stmt['line_num']} | {stmt['section']} | {stmt['logger_type']} | "
                   f"{stmt['log_level']} | `{stmt['message']}` | `{stmt['full_call']}` | `{stmt['raw_args']}` |\n")

    def _write_sequential_flow(self, f, statements: List[Dict]) -> None:
        """Write sequential execution flow."""
        f.write("\n## Sequential Flow by Section\n\n")
        f.write("Logging calls in execution order, organized by code sections:\n\n")
        
        current_section = None
        for stmt in sorted(statements, key=lambda x: x["line_num"]):
            if stmt["section"] != current_section:
                f.write(f"\n### 📍 {stmt['section']}\n\n")
                current_section = stmt["section"]
            
            f.write(f"**Line {stmt['line_num']}**: {stmt['full_call']}\n")
    
    def _write_section_summary(self, f, sections: Dict[str, Tuple[int, int]]) -> None:
        """Write section boundaries summary."""
        f.write(f"\n## Detected Code Sections ({len(sections)})\n\n")
        f.write("| Section | Start Line | End Line | Lines |\n")
        f.write("|---------|------------|----------|-------|\n")
        
        for section_name, (start, end) in sorted(sections.items(), key=lambda x: x[1][0]):
            line_count = end - start + 1
            f.write(f"| {section_name} | {start} | {end} | {line_count} |\n")


def main() -> None:
    """Main execution function."""
    # Find input file - check current directory first, then parent
    input_files = glob.glob("Tesseract_Master_IPA_Train_v*.py")
    
    if not input_files:
        # Fall back to parent directory
        input_files = glob.glob("/Users/jmi/Tesseract-Local-mpluto/Tesseract_Master_IPA_Train_v*.py")
    
    if not input_files:
        print("Error: No Tesseract_Master_IPA_Train_v*.py files found!")
        return
    
    # Use the most recent file (highest version number)
    input_file = sorted(input_files)[-1]
    output_file = "logging_analysis_report.md"
    
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found!")
        return
    
    print(f"Extracting logging statements from {input_file}...")
    
    try:
        # Extract statements
        extractor = LoggingStatementExtractor()
        statements, sections = extractor.extract_statements(input_file)
        
        print(f"Found {len(sections)} code sections")
        print(f"Extracted {len(statements)} logging statements")
        
        # Generate report
        generator = LoggingReportGenerator()
        generator.generate_report(statements, sections, output_file)
        
        print(f"Report generated: {output_file}")
        print("\nReview the markdown report to see what each logging call outputs.")
        
    except Exception as e:
        print(f"Error during extraction: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

