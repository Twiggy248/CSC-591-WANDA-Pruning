"""Extract completed pruning experiment timings from a tqdm log into CSV."""
import argparse
import csv
import re
from pathlib import Path


def parse_log(log_filename, output_filename):
    """Return one row per completed run, using its final tqdm timing."""
    raw = Path(log_filename).read_bytes()
    encoding = 'utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    lines = raw.decode(encoding).splitlines()
    methods = {
        'baseline magnitude pruning': 'magnitude',
        'basline wanda pruning': 'wanda',
        'baseline wanda pruning': 'wanda',
        'variant wanda pruning': 'wanda_variant',
        'magnitude and wanda n:m pruning': 'nm',
    }
    model = method = sparsity = None
    pending = None
    nm_index = 0
    data = []

    for line in lines:
        line = line.strip()
        model_match = re.match(r'Model in Use:\s*(.+)', line)
        sparsity_match = re.match(r'\*\s*([\d.]+)%\s*Sparsity', line)
        progress = re.search(r'Iterating\.\.\.:\s*100%\|.*?\|\s*(\d+)/(\d+)\s*\[[^,]+,\s*([\d.]+)\s*(s/it|it/s)\]', line)

        # Flush the previous run when a new experiment begins.
        if model_match or line.lower() in methods or line == 'Baseline Model' or sparsity_match:
            if pending is not None:
                data.append(pending)
                pending = None

        if model_match:
            model = model_match.group(1).strip()
            method = sparsity = None
        elif line == 'Baseline Model':
            method = sparsity = None
        elif line.lower() in methods:
            method = methods[line.lower()]
            sparsity = None
            nm_index = 0
        elif sparsity_match:
            # Normalize floating-point artifacts; store as a fraction.
            sparsity = round(float(sparsity_match.group(1)) / 100, 12)
            if method == 'nm':
                nm_index += 1
        elif progress and model is not None and method is not None and sparsity is not None:
            completed, iterations = map(int, progress.group(1, 2))
            if completed != iterations or iterations == 0:
                continue
            runtime = float(progress.group(3))
            if progress.group(4) == 'it/s':
                if runtime == 0:
                    continue
                runtime = 1 / runtime
            # N:M runs alternate magnitude and WANDA in run.py.
            run_method = method
            if method == 'nm':
                run_method = 'magnitude_nm' if nm_index % 2 else 'wanda_nm'
            # Replace duplicate 100% updates with the final summary.
            pending = {
                'model': model,
                'method': run_method,
                'sparsity': sparsity,
                'average_runtime_seconds': round(runtime, 6),
                'iterations': iterations,
            }

    if pending is not None:
        data.append(pending)

    with open(output_filename, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=[
            'model', 'method', 'sparsity', 'average_runtime_seconds', 'iterations'
        ])
        writer.writeheader()
        writer.writerows(data)
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log_filename', help='Input log file')
    parser.add_argument('output_filename', nargs='?', default='execution_times.csv', help='Output CSV file')
    args = parser.parse_args()
    rows = parse_log(args.log_filename, args.output_filename)
    print(f'Saved {len(rows)} completed runs to {args.output_filename}')

