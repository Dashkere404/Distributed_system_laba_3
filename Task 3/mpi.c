#include <stdio.h>
#include <stdlib.h>
#include "timer.h"
#include <math.h>
#include <mpi.h>
#include <string.h>

// Объявление констант
#define G 6.67430e-11
#define delta_t 0.01

// Глобальные массивы для суммарных сил
int *sizes = NULL;
int *displs = NULL;
double *local_f = NULL; 
double *global_f = NULL;

// Глобальные переменные
int num_steps;
int N;
FILE *outfile;
int comm_sz;


// Структура точки
typedef struct {
    double m;
    double x;
    double y;
    double z;
    double vx;
    double vy;
    double vz;
} Point;

//Глобальные структуры
Point *points = NULL;
Point *output_points = NULL;
MPI_Datatype MPI_POINT;

//Массив размеров
void BuildSizes(int comm_sz, int N, int *sizes){
    for (int i = 0; i < comm_sz; i++){
        sizes[i] = (N/comm_sz);
        if (i < N%comm_sz) sizes[i]++;
    }
}

//Массив смещений
void BuildDispls(int comm_sz, int *sizes, int *displs){
    displs[0] = 0;
    for (int i=1; i<comm_sz; i++){
        displs[i] = displs[i-1] + sizes[i-1];
    }
}

//Структура точки (для определения Datatype)
void BuildMpiTypePoint ( MPI_Datatype *mpi_point_datatype){
    int array_of_block_lenghts[7] = {1, 1, 1, 1, 1, 1, 1};
    MPI_Aint addr[7];
    Point sample;
    MPI_Get_address(&sample.m, &addr[0]);
    MPI_Get_address(&sample.x, &addr[1]);
    MPI_Get_address(&sample.y, &addr[2]);
    MPI_Get_address(&sample.z, &addr[3]);
    MPI_Get_address(&sample.vx, &addr[4]);
    MPI_Get_address(&sample.vy, &addr[5]);
    MPI_Get_address(&sample.vz, &addr[6]);
    MPI_Aint array_of_displs[7];
    MPI_Datatype array_of_types[7];
    for (int i = 0; i<7; i++){
        array_of_displs[i] = addr[i] - addr[0];
        array_of_types[i] = MPI_DOUBLE;
    }
    MPI_Type_create_struct (7, array_of_block_lenghts, array_of_displs, array_of_types, mpi_point_datatype);
    MPI_Type_commit(mpi_point_datatype);
}
// Подсчёт суммарных сил точек
void compute_forces(int my_rank){
    // Обнуление между итерациями
    for(int i=0; i<3*N; i++) {
        local_f[i] = 0.0;
    }

    // Проход по массиву потока
    for (int q = 1 + my_rank; q < N; q += comm_sz){
        for (int k = 0; k < q; k++){
            double dx = points[k].x - points[q].x;
            double dy = points[k].y - points[q].y;
            double dz = points[k].z - points[q].z;

            double r = sqrt(dx*dx + dy*dy + dz*dz);
            double factor = G * points[k].m * points[q].m / (r * r * r);

            // fx — [0..N-1], fy — [N..2N-1], fz — [2N..3N-1]
            local_f[k] += factor * dx;
            local_f[q] -= factor * dx;
            local_f[N + k] += factor * dy;
            local_f[N + q] -= factor * dy;
            local_f[2*N + k] += factor * dz;
            local_f[2*N + q] -= factor * dz;
        }
    }
    MPI_Allreduce(local_f, global_f, 3*N, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}
// Обновление координат и скорости
void update_coord(int my_rank){
    // Проход по элементам потока
    for (int i = 0; i < N; i++){
        points[i].x += points[i].vx * delta_t;
        points[i].vx += global_f[i] * delta_t / points[i].m;

        points[i].y += points[i].vy * delta_t;
        points[i].vy += global_f[N + i] * delta_t / points[i].m;

        points[i].z += points[i].vz * delta_t;
        points[i].vz += global_f[2*N + i] * delta_t / points[i].m;
    }
}

void *thread_main(int my_rank){    
    for (int step = 0; step < num_steps; step++) {
        double t = (step + 1) * delta_t;
        compute_forces(my_rank);
        update_coord(my_rank);
        // Вывод в CSV
        if (my_rank == 0) {
            fprintf(outfile, "%.6f", t);
            for (int i = 0; i < N; i++) fprintf(outfile, " %.6f %.6f", points[i].x, points[i].y);
            fprintf(outfile, "\n");
        }
    }
    return NULL;
}

int main(int argc, char* argv[]){
    FILE *infile = NULL;
    int my_rank;

    //Инициализация MPI окружения
    MPI_Init(NULL, NULL);

    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    
    //Регистрация структуры точки
    BuildMpiTypePoint(&MPI_POINT);

    sizes = calloc(comm_sz, sizeof(int));
    displs = calloc(comm_sz, sizeof(int));

    if (my_rank==0){
        // Чтение аргументов командной строки: tend, filename  
        double tend = atof(argv[1]);
        char* filename = argv[2];

        // Открытие входного файла с данными
        infile = fopen(filename, "r");

        // Чтение первой строки файла и запись в N
        fscanf(infile, "%d", &N);

        // Количество шагов 
        num_steps = (int)(tend / delta_t);
    }
    //Отдаём всем потокам N, num_steps
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&num_steps, 1, MPI_INT, 0, MPI_COMM_WORLD);

    //Создаём массивы размеров и смещений
    BuildSizes(comm_sz, N, sizes);
    BuildDispls(comm_sz, sizes, displs);

    //Массивы входных и выходных точек
    points = malloc(N * sizeof(Point));
    output_points = malloc(N * sizeof(Point));

    if (my_rank==0){
        // Чтение всех точек
        for(int i=0; i<N; i++) {
            fscanf(infile, "%lf %lf %lf %lf %lf %lf %lf", 
                &points[i].m, 
                &points[i].x, &points[i].y, &points[i].z,
                &points[i].vx, &points[i].vy, &points[i].vz);            
        }
        fclose(infile);
    }
    //Отдаём всем потокам точки
    MPI_Bcast(points, N, MPI_POINT, 0, MPI_COMM_WORLD);

    // Инициализация точек и выделение памяти под локальные массивы
    local_f = calloc(3*N, sizeof(double)); 
    global_f = calloc(3*N, sizeof(double));

    if (my_rank==0){
        // Открываем файл для записи результатов
        outfile = fopen("output.csv", "w");
        
        // Запись начального состояния
        fprintf(outfile, "%.6f", 0.0);
        for(int i=0; i<N; i++) {
            fprintf(outfile, " %.6f %.6f", points[i].x, points[i].y);
        }
        fprintf(outfile, "\n");
    }

    double start, finish;
    GET_TIME(start);
    //Основной запуск расчётов
    thread_main(my_rank);

    // Остановка таймера
    GET_TIME(finish);
    //Освобождение памяти структуры
    MPI_Type_free(&MPI_POINT);
    
    if (my_rank==0){
        printf("Simulation time: %.6f seconds\n", finish - start);
        fclose(outfile);
    }
    MPI_Finalize();
    return 0;
}
