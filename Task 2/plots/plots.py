import re
import matplotlib.pyplot as plt

def parse_file(filename, np):
    sizes, times, speedups, effs = [], [], [], []
    with open(filename, 'r', encoding='utf-8') as f:
        text = f.read()

    blocks = text.split("Запуск:")
    for b in blocks[1:]:
        m = re.search(r'размер матрицы (\d+)', b)
        t_par = re.search(r'Время параллельного Кэннона:\s*([\d.]+)', b)
        t_ser = re.search(r'Время последовательного умножения:\s*([\d.]+)', b)
        s = re.search(r'Ускорение:\s*([\d.]+)', b)
        e = re.search(r'Эффективность:\s*([\d.]+)', b)
        if m and t_par and t_ser and s and e:
            sizes.append(int(m.group(1)))
            times.append(float(t_par.group(1)))
            speedups.append(float(s.group(1)))
            effs.append(float(e.group(1)))
    return sizes, times, speedups, effs

data = {}
for np, fname in [(4, 'results_np4.txt'), (9, 'results_np9.txt'), (16, 'results_np16.txt')]:
    data[np] = parse_file(fname, np)

#время
plt.figure()
for np in [4, 9, 16]:
    sizes, times, _, _ = data[np]
    plt.plot(sizes, times, marker='o', label=f'p={np}')
plt.xlabel('Размер матрицы n')
plt.ylabel('Время, с')
plt.title('Время выполнения алгоритма Кэннона')
plt.legend()
plt.grid(True)
plt.savefig('time.png', dpi=150)
plt.close()

#ускорение
plt.figure()
for np in [4, 9, 16]:
    sizes, _, speedups, _ = data[np]
    plt.plot(sizes, speedups, marker='s', label=f'p={np}')
plt.xlabel('Размер матрицы n')
plt.ylabel('Ускорение S')
plt.title('Ускорение алгоритма Кэннона')
plt.legend()
plt.grid(True)
plt.savefig('speedup.png', dpi=150)
plt.close()

#эффективность
plt.figure()
for np in [4, 9, 16]:
    sizes, _, _, effs = data[np]
    plt.plot(sizes, effs, marker='^', label=f'p={np}')
plt.xlabel('Размер матрицы n')
plt.ylabel('Эффективность E')
plt.title('Эффективность алгоритма Кэннона')
plt.legend()
plt.grid(True)
plt.savefig('efficiency.png', dpi=150)
plt.close()

print("Готово: time.png, speedup.png, efficiency.png")