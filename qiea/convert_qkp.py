"""
convert_qkp.py

Converts a standard QKP benchmark .txt file into the project's
items.xlsx + info.xlsx + q_matrix.npy format.

QKP .txt format:
  Line 1:   n
  Next:     n linear profit values (p_i)
  Next:     Upper-triangular Q matrix:
              Row 1: q_{1,2}, q_{1,3}, ..., q_{1,n}   (n-1 values)
              Row 2: q_{2,3}, q_{2,4}, ..., q_{2,n}   (n-2 values)
              ...
              Row n-1: q_{n-1,n}                       (1 value)
  Next:     n weight values (w_i)
  Last:     Capacity C

Usage:
  python -m qiea.convert_qkp --input path/to/file.txt --name 500_R_G_DR_25
  python -m qiea.convert_qkp --input path/to/file.txt  (auto-names from filename)
"""

import os
import argparse
import numpy as np
import pandas as pd


def _read_all_numbers(filepath):
    """Read all whitespace-separated integers from a text file."""
    numbers = []
    with open(filepath, "r") as f:
        for line in f:
            for token in line.strip().split():
                try:
                    numbers.append(int(token))
                except ValueError:
                    continue
    return numbers


def parse_qkp_txt(filepath):
    """
    Parse a QKP benchmark text file.

    Returns
    -------
    dict with keys: n, profits, q_matrix, weights, capacity
    """
    nums = _read_all_numbers(filepath)
    idx = 0

    # 1. Number of items
    n = nums[idx]; idx += 1

    # 2. Linear profits
    profits = np.array(nums[idx: idx + n], dtype=int)
    idx += n

    # 3. Upper-triangular Q matrix
    q_matrix = np.zeros((n, n), dtype=int)
    for i in range(n - 1):
        row_len = n - 1 - i          # row i has (n-1-i) values
        row_vals = nums[idx: idx + row_len]
        idx += row_len
        for j_offset, val in enumerate(row_vals):
            j = i + 1 + j_offset
            q_matrix[i, j] = val
            q_matrix[j, i] = val      # make symmetric

    # 4. Weights
    weights = np.array(nums[idx: idx + n], dtype=int)
    idx += n

    # 5. Capacity
    capacity = nums[idx]; idx += 1

    print(f"  Parsed: n={n}, capacity={capacity}")
    print(f"  Profits range: [{profits.min()}, {profits.max()}]")
    print(f"  Weights range: [{weights.min()}, {weights.max()}]")
    print(f"  Q matrix non-zeros: {np.count_nonzero(q_matrix)} / {n*n}")
    print(f"  Total numbers consumed: {idx} / {len(nums)}")

    return {
        "n": n,
        "profits": profits,
        "q_matrix": q_matrix,
        "weights": weights,
        "capacity": capacity,
    }


def save_qkp_as_project_format(parsed, output_dir):
    """
    Save parsed QKP data in the project's standard format:
      - items.xlsx  (columns: p, w)
      - info.xlsx   (rows: n, c  with column 'value')
      - q_matrix.npy
    """
    os.makedirs(output_dir, exist_ok=True)

    # items.xlsx
    df_items = pd.DataFrame({
        "p": parsed["profits"],
        "w": parsed["weights"],
    })
    items_path = os.path.join(output_dir, "items.xlsx")
    df_items.to_excel(items_path, index=False)
    print(f"  Saved {items_path}")

    # info.xlsx
    df_info = pd.DataFrame(
        {"value": [parsed["n"], parsed["capacity"]]},
        index=["n", "c"]
    )
    info_path = os.path.join(output_dir, "info.xlsx")
    df_info.to_excel(info_path, index_label="param")
    print(f"  Saved {info_path}")

    # q_matrix.npy
    q_path = os.path.join(output_dir, "q_matrix.npy")
    np.save(q_path, parsed["q_matrix"])
    print(f"  Saved {q_path}  (shape={parsed['q_matrix'].shape})")


def convert_qkp(input_path, name=None, base_dir=None):
    """
    Full conversion pipeline: .txt → items.xlsx + info.xlsx + q_matrix.npy

    Parameters
    ----------
    input_path : str   path to the QKP .txt file
    name       : str   dataset name (used as folder name); if None, uses filename stem
    base_dir   : str   base directory for output; defaults to qiea/data/qkp/
    """
    if name is None:
        name = os.path.splitext(os.path.basename(input_path))[0]

    if base_dir is None:
        # Default: qiea/data/qkp/ relative to this file
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "qkp")

    output_dir = os.path.join(base_dir, name)

    print(f"Converting QKP file: {input_path}")
    print(f"Output directory:    {output_dir}")

    parsed = parse_qkp_txt(input_path)
    save_qkp_as_project_format(parsed, output_dir)

    print(f"Done! Dataset '{name}' ready at {output_dir}")
    return output_dir


def batch_convert(input_dir, base_dir=None):
    """Convert all .txt files in a directory."""
    txt_files = [f for f in os.listdir(input_dir) if f.endswith(".txt")]
    if not txt_files:
        print(f"No .txt files found in {input_dir}")
        return

    print(f"Found {len(txt_files)} QKP file(s) to convert.\n")
    for fname in sorted(txt_files):
        fpath = os.path.join(input_dir, fname)
        try:
            convert_qkp(fpath, base_dir=base_dir)
        except Exception as e:
            print(f"  ERROR converting {fname}: {e}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert QKP .txt benchmark to project format")
    parser.add_argument("--input", required=True,
                        help="Path to a single .txt file or a directory of .txt files")
    parser.add_argument("--name", default=None,
                        help="Dataset name (folder name). Ignored in batch mode.")
    parser.add_argument("--outdir", default=None,
                        help="Base output directory (default: qiea/data/qkp/)")
    args = parser.parse_args()

    if os.path.isdir(args.input):
        batch_convert(args.input, base_dir=args.outdir)
    else:
        convert_qkp(args.input, name=args.name, base_dir=args.outdir)
