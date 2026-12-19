#include <mpi.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace std;
using Vec = vector<double>;

int n, p, myRank;

// Give the first partitions any extra rows or columns.
struct Partition {
    vector<int> counts, offsets;

    Partition(int parts) : counts(parts, n / parts), offsets(parts) {
        for (int i = 0; i < n % parts; i++)
            counts[i]++;
        for (int i = 1; i < parts; i++)
            offsets[i] = offsets[i - 1] + counts[i - 1];
    }
};

void localMultiply(const Vec& A, const Vec& x, Vec& y, int rows, int cols, int start = 0) {
    for (int i = 0; i < rows; i++) {
        double sum = 0;
        for (int j = 0; j < cols; j++)
            sum += A[i * cols + j] * x[start + j];
        y[i] = sum;
    }
}

// Pack blocks only when splitting columns.
Vec scatterMatrix(const Vec& A, const Partition& rows, const Partition& cols) {
    int pc = cols.counts.size();
    bool pack = myRank == 0 && pc > 1;
    vector<int> counts(p), offsets(p);
    Vec packed;
    if (pack) packed.reserve(n * n);

    int pos = 0;
    for (int q = 0; q < p; q++) {
        int r = q / pc, c = q % pc;
        int height = rows.counts[r], width = cols.counts[c];
        counts[q] = height * width;
        offsets[q] = pos;

        pos += counts[q];

        if (pack) {
            for (int i = 0; i < height; i++) {
                int first = (rows.offsets[r] + i) * n + cols.offsets[c];
                for (int j = 0; j < width; j++)
                    packed.push_back(A[first + j]);
            }
        }
    }

    Vec localA(counts[myRank]);
    const Vec& data = pack ? packed : A;
    MPI_Scatterv(data.data(), counts.data(), offsets.data(), MPI_DOUBLE,
                 localA.data(), counts[myRank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
    return localA;
}

// Each process computes a slice of y.
void multiplyRows(const Vec& A, Vec& x, Vec& y) {
    Partition rows(p), cols(1);
    int m = rows.counts[myRank];
    Vec localA = scatterMatrix(A, rows, cols);
    Vec localY(m);

    MPI_Bcast(x.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    localMultiply(localA, x, localY, m, n);
    MPI_Gatherv(localY.data(), m, MPI_DOUBLE, y.data(), rows.counts.data(),
                rows.offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
}

// Each process contributes to every entry of y.
void multiplyColumns(const Vec& A, const Vec& x, Vec& y) {
    Partition rows(1), cols(p);
    int k = cols.counts[myRank];
    Vec localA = scatterMatrix(A, rows, cols);
    Vec localX(k), localY(n);

    MPI_Scatterv(x.data(), cols.counts.data(), cols.offsets.data(), MPI_DOUBLE,
                 localX.data(), k, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    localMultiply(localA, localX, localY, n, k);
    MPI_Reduce(localY.data(), y.data(), n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
}

// Assign one matrix block per process.
void multiplyBlocks(const Vec& A, Vec& x, Vec& y) {
    int grid[2] = {0, 0};
    MPI_Dims_create(p, 2, grid);
    int r = myRank / grid[1], c = myRank % grid[1];

    Partition rows(grid[0]), cols(grid[1]);
    int m = rows.counts[r], k = cols.counts[c];
    Vec localA = scatterMatrix(A, rows, cols);
    Vec localY(m), rowY(m);

    MPI_Bcast(x.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    localMultiply(localA, x, localY, m, k, cols.offsets[c]);

    MPI_Comm rowComm, colComm;
    MPI_Comm_split(MPI_COMM_WORLD, r, c, &rowComm);
    MPI_Comm_split(MPI_COMM_WORLD, c, r, &colComm);

    // Reduce each row, then gather in column 0.
    MPI_Reduce(localY.data(), rowY.data(), m, MPI_DOUBLE, MPI_SUM, 0, rowComm);
    if (c == 0)
        MPI_Gatherv(rowY.data(), m, MPI_DOUBLE, y.data(), rows.counts.data(),
                    rows.offsets.data(), MPI_DOUBLE, 0, colComm);

    MPI_Comm_free(&rowComm);
    MPI_Comm_free(&colComm);
}

void measure(string method, const Vec& A, Vec& x, int repeats) {
    Vec y(n), times;
    for (int i = 0; i < repeats + 2; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        if (method == "serial")       localMultiply(A, x, y, n, n);
        else if (method == "rows")    multiplyRows(A, x, y);
        else if (method == "columns") multiplyColumns(A, x, y);
        else                          multiplyBlocks(A, x, y);

        double elapsed = MPI_Wtime() - start;
        double maxTime = 0;
        MPI_Reduce(&elapsed, &maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (myRank == 0 && i >= 2)  // Skip two warm-up runs.
            times.push_back(maxTime);
    }

    if (myRank == 0) {
        sort(times.begin(), times.end());
        double median = (times[(repeats - 1) / 2] + times[repeats / 2]) / 2;
        cout << n << ',' << p << ',' << method << ',' << median << '\n';
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int repeats = 9;
    if (myRank == 0) {
        if (argc > 1) n = atoi(argv[1]);
        else {
            cerr << "Введите n: ";
            cin >> n;
        }
        if (argc > 2) repeats = atoi(argv[2]);
        cout.precision(12);
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&repeats, 1, MPI_INT, 0, MPI_COMM_WORLD);

    Vec A, x(n);
    if (myRank == 0) {
        A.resize(n * n);
        mt19937 gen(42);
        uniform_real_distribution<double> dist(0, 10);
        for (double& a : A) a = dist(gen);
        for (double& v : x) v = dist(gen);
    }

    if (p == 1) measure("serial", A, x, repeats);
    measure("rows", A, x, repeats);
    measure("columns", A, x, repeats);
    measure("blocks", A, x, repeats);

    MPI_Finalize();
    return 0;
}
