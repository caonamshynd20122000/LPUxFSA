#!/usr/bin/env python3
import os
import re
import sys
from collections import defaultdict

# 1. Ðu?ng d?n thu m?c gen-collateral (có th? truy?n qua tham s? dòng l?nh)
GEN_DIR = sys.argv[1] if len(sys.argv) > 1 else "/data/namcv10/chipyard-fsa/sims/verilator/generated-src/chipyard.harness.TestHarness.FSA32X32Int8Config/gen-collateral"
TOP_MODULE = "AXI4FSA"

if not os.path.isdir(GEN_DIR):
    print(f"Error: Directory not found: {GEN_DIR}")
    sys.exit(1)

print(f"[*] Scanning Verilog/SystemVerilog files in: {GEN_DIR}")

# 2. Quét t?t c? file .sv và .v d? map: module_name -> file_path
module_to_file = {}
file_to_modules = defaultdict(set)

module_def_regex = re.compile(r'^\s*module\s+([a-zA-Z0-9_$]+)', re.MULTILINE)

all_files = [os.path.join(GEN_DIR, f) for f in os.listdir(GEN_DIR) if f.endswith(('.sv', '.v'))]

for fpath in all_files:
    fname = os.path.basename(fpath)
    with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        for mod in module_def_regex.findall(content):
            module_to_file[mod] = fname
            file_to_modules[fname].add(mod)

if TOP_MODULE not in module_to_file:
    print(f"[!] Error: Top module '{TOP_MODULE}' not found in directory!")
    sys.exit(1)

print(f"[*] Found {len(module_to_file)} total defined modules across {len(all_files)} files.")

# 3. Phân tích các module con du?c instantiate bên trong t?ng module
# CIRCT format: ModuleName #(...) instance_name ( ... ) ho?c ModuleName instance_name (
inst_regex = re.compile(r'\b([a-zA-Z0-9_$]+)\s*(?:#\s*\(.*?\)\s*)?[a-zA-Z0-9_$]+\s*\(', re.DOTALL)

children_map = defaultdict(set)

for mod_name, fname in module_to_file.items():
    fpath = os.path.join(GEN_DIR, fname)
    with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
        # Xóa comment tru?c khi parse d? tránh match nh?m
        content = re.sub(r'//.*', '', f.read())
        content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)
        
        matches = inst_regex.findall(content)
        for child in matches:
            if child in module_to_file and child != mod_name:
                children_map[mod_name].add(child)

# 4. Truy v?t d? quy (DFS) d? in cây phân c?p và gom danh sách file
visited_modules = set()
required_files = set()

def print_tree(mod, level=0, prefix=""):
    visited_modules.add(mod)
    fname = module_to_file.get(mod, "Unknown")
    required_files.add(fname)
    
    indent = "    " * level
    branch = "+-- " if level > 0 else ""
    print(f"{indent}{branch}[B?c {level}] {mod}  -->  ({fname})")
    
    children = sorted(list(children_map.get(mod, set())))
    for child in children:
        if child not in visited_modules:
            print_tree(child, level + 1)
        else:
            child_fname = module_to_file.get(child, "Unknown")
            print(f"{indent}    +-- [B?c {level + 1}] {child} (Ðã xu?t hi?n ? trên)")

print("\n" + "="*80)
print(f"           CÂY PHÂN C?P CÁC B?C C?A MODULE: {TOP_MODULE}")
print("="*80)
print_tree(TOP_MODULE)

print("\n" + "="*80)
print(f"                   T?NG K?T TÀI NGUYÊN C?A {TOP_MODULE}")
print("="*80)
print(f"- T?ng s? module con tr?c ti?p và gián ti?p: {len(visited_modules)}")
print(f"- T?ng s? file .sv/.v th?c s? c?n thi?t:      {len(required_files)} / {len(all_files)} file")

# 5. Xu?t filelist 'fsa_filelist.f' d? c?m th?ng vào Makefile
filelist_path = os.path.join(os.getcwd(), "fsa_filelist.f")
with open(filelist_path, "w") as f:
    for fname in sorted(required_files):
        f.write(f"{os.path.join(GEN_DIR, fname)}\n")

print(f"\n[+] Ðã luu danh sách du?ng d?n file tuy?t d?i vào: {filelist_path}")
print("\n>>> Danh sách các file rút g?n cho Makefile (ch? n?p dúng nh?ng file này):")
for fname in sorted(required_files):
    print(f"    $(GEN_DIR)/{fname} \\")
