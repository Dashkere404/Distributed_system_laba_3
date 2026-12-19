import csv
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt

SIZES = [512, 1024, 2048, 4096]
PROCS = [1, 2, 4]  # 1 нужен для последовательного эталона
REPEATS = 9
METHODS = {'rows': 'По строкам', 'columns': 'По столбцам', 'blocks': 'По блокам'}


def main():
    root = Path(__file__).resolve().parent
    out = root / 'results'
    out.mkdir(exist_ok=True)
    exe = out / 'main'
    subprocess.run(['mpic++', '-O3', '-std=c++17', str(root / 'main.cpp'),
                    '-o', str(exe)], check=True)

    times = {}
    metrics = []
    for n in SIZES:
        for p in PROCS:
            print(f'n = {n}, p = {p}', flush=True)
            output = subprocess.check_output(
                ['mpirun', '-np', str(p), str(exe), str(n), str(REPEATS)], text=True)
            for line in csv.reader(output.splitlines()):
                method = line[2]
                times[n, p, method] = float(line[3])

        for p in PROCS:
            for method in METHODS:
                t = times[n, p, method]
                speedup = times[n, 1, 'serial'] / t
                metrics.append([n, p, method, t, speedup, 100 * speedup / p])

    with (out / 'results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['n', 'p', 'method', 'time_s', 'speedup', 'efficiency_pct'])
        writer.writerows(metrics)

    for col, filename, ylabel in [(3, 'time', 'Время, с'),
                                   (4, 'speedup', 'Ускорение'),
                                   (5, 'efficiency', 'Эффективность, %')]:
        fig, axes = plt.subplots(1, len(SIZES), figsize=(4 * len(SIZES), 4), squeeze=False)
        for ax, n in zip(axes[0], SIZES):
            for method, name in METHODS.items():
                values = [r[col] for r in metrics if r[0] == n and r[2] == method]
                ax.plot(PROCS, values, 'o-', label=name)
            if col == 3:
                ax.axhline(times[n, 1, 'serial'], color='gray', ls='--', label='Последовательно')
            elif col == 4:
                ax.plot(PROCS, PROCS, '--', color='gray', label='Идеал')
            else:
                ax.axhline(100, color='gray', ls='--', label='Идеал')
            ax.set(title=f'n = {n}', xlabel='Число процессов', ylabel=ylabel, xticks=PROCS)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f'{filename}.png', dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(PROCS), figsize=(4 * len(PROCS), 4), squeeze=False)
    for ax, p in zip(axes[0], PROCS):
        for method, name in METHODS.items():
            ax.plot(SIZES, [times[n, p, method] for n in SIZES], 'o-', label=name)
        ax.set(title=f'p = {p}', xlabel='Размер матрицы', ylabel='Время, с', xticks=SIZES)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'time_by_size.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
