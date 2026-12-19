#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>

int process_count = 0;  // общее кол-во процессов
int process_rank = 0;   // ранг текущего процесса
int grid_size = 0;      // размер решетки процессов
int grid_coords[2];     // координаты процесса в решетке (0 стр, 1 cтлб)
MPI_Comm comm_grid;     // коммуникатор решетки процессов
MPI_Comm comm_row;      // коммуникатор строки решетки
MPI_Comm comm_col;      // коммуникатор столбца решетки
int matrix_size = 1000; // размер матрицы

// создание коммуникаторов
void create_communicators(void)
{
    int dim_size[2] = {grid_size, grid_size}; // размеры решетки по каждой оси
    int periodic[2] = {0, 0};                 // периодичность по каждому измерению

    // двумерная решетка
    MPI_Cart_create(MPI_COMM_WORLD, 2, dim_size, periodic, 1, &comm_grid);
    MPI_Cart_coords(comm_grid, process_rank, 2, grid_coords);

    // коммуникатор строки
    int subdims[2] = {0, 1};
    MPI_Cart_sub(comm_grid, subdims, &comm_row);

    // коммуникатор столбца
    subdims[0] = 1, subdims[1] = 0;
    MPI_Cart_sub(comm_grid, subdims, &comm_col);
}

// заполнение матриц A B числами от 0.0 до 1.0
void random_data(double *matrix_A, double *matrix_B, int size)
{
    srand(676767);
    for (int i = 0; i < size * size; i++)
    {
        matrix_A[i] = (double)rand() / RAND_MAX;
        matrix_B[i] = (double)rand() / RAND_MAX;
    }
}

void process_initialization(double **matrix_A, double **matrix_B, double **matrix_C,
                            double **block_A, double **block_B, double **block_C,
                            int *size, int *block_size)
{
    // задание размера матрицы
    if (process_rank == 0)
    {
        *size = matrix_size;
        // проверка кратен ли размер матрицы размеру решетки процессов
        if (*size % grid_size != 0)
        {
            printf("Размер матрицы %d не кратен размеру решетки %d\n", *size, grid_size);
            *size = -1; // сигнал об ошибке
        }
    }
    // передача размера всем процессам
    MPI_Bcast(size, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // если кратность не соблюдается - выходим
    if (*size < 0)
    {
        MPI_Finalize();
        exit(1);
    }

    // выделение блоков под каждый процесс
    *block_size = *size / grid_size;
    *block_A = (double *)malloc((*block_size) * (*block_size) * sizeof(double));
    *block_B = (double *)malloc((*block_size) * (*block_size) * sizeof(double));
    *block_C = (double *)malloc((*block_size) * (*block_size) * sizeof(double));

    for (int i = 0; i < (*block_size) * (*block_size); i++)
        (*block_C)[i] = 0.0;

    // выделение полных матриц и их заполнение
    if (process_rank == 0)
    {
        *matrix_A = (double *)malloc((*size) * (*size) * sizeof(double));
        *matrix_B = (double *)malloc((*size) * (*size) * sizeof(double));
        *matrix_C = (double *)malloc((*size) * (*size) * sizeof(double));
        random_data(*matrix_A, *matrix_B, *size);
    }
}

// распределение блоков матриц A и B по процессам и выполнение начальных сдвигов Кэннона
void data_distribution(double *matrix_A, double *matrix_B, double *block_A, double *block_B,
                       int size, int block_size)
{
    // раздача блоков от нулевого процесса остальным
    if (process_rank == 0)
    {
        for (int i = 0; i < grid_size; i++)
        {
            for (int j = 0; j < grid_size; j++)
            {
                double *buf_A = (double *)malloc(block_size * block_size * sizeof(double));
                double *buf_B = (double *)malloc(block_size * block_size * sizeof(double));
                for (int bi = 0; bi < block_size; bi++)
                    for (int bj = 0; bj < block_size; bj++)
                    {
                        // блок из матрицы A
                        buf_A[bi * block_size + bj] = matrix_A[(i * block_size + bi) * size + (j * block_size + bj)];
                        // блок из матрицы B
                        buf_B[bi * block_size + bj] = matrix_B[(i * block_size + bi) * size + (j * block_size + bj)];
                    }
                // ранг получателя
                int rank_dest = i * grid_size + j;
                // если получатель - нулевой процесс, блоки копируются
                if (rank_dest == 0)
                {
                    memcpy(block_A, buf_A, block_size * block_size * sizeof(double));
                    memcpy(block_B, buf_B, block_size * block_size * sizeof(double));
                }
                // иначе отправляются
                else
                {
                    MPI_Send(buf_A, block_size * block_size, MPI_DOUBLE, rank_dest, 0, MPI_COMM_WORLD);
                    MPI_Send(buf_B, block_size * block_size, MPI_DOUBLE, rank_dest, 1, MPI_COMM_WORLD);
                }
                free(buf_A);
                free(buf_B);
            }
        }
    }
    else
    {
        MPI_Recv(block_A, block_size * block_size, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(block_B, block_size * block_size, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // начальные сдвиги A и B
    // цикл по координате i для A
    for (int i = 0; i < grid_coords[0]; i++)
    {
        int dest = (grid_coords[1] - 1 + grid_size) % grid_size; // сосед слева
        int source = (grid_coords[1] + 1) % grid_size;           // сосед справа
        // отправка блока соседу слева и получение блока от соседа справа
        MPI_Sendrecv_replace(block_A, block_size * block_size, MPI_DOUBLE, dest, 10, source, 10, comm_row, MPI_STATUS_IGNORE);
    }
    // цикл по координате j для B
    for (int i = 0; i < grid_coords[1]; i++)
    {
        int dest = (grid_coords[0] - 1 + grid_size) % grid_size; // сосед сверху
        int source = (grid_coords[0] + 1) % grid_size;           // сосед снизу
        // отправка блоку соседу сверху и получение блока от соседа снизу
        MPI_Sendrecv_replace(block_B, block_size * block_size, MPI_DOUBLE, dest, 20, source, 20, comm_col, MPI_STATUS_IGNORE);
    }
}

// умножение блоков
void block_multiplication(double *block_A, double *block_B, double *block_C, int block_size)
{
    for (int i = 0; i < block_size; i++)
    {
        for (int k = 0; k < block_size; k++)
        {
            double a = block_A[i * block_size + k]; // элемент ik блока A
            for (int j = 0; j < block_size; j++)
            {
                double b = block_B[k * block_size + j]; // элемент kj блока B
                block_C[i * block_size + j] += a * b;
            }
        }
    }
}

// цикл алгоритма Кэннона
void cannon_multiplication(double *block_A, double *block_B, double *block_C, int block_size)
{
    for (int i = 0; i < grid_size; i++)
    {
        // умножаем блоки A B и прибавляем резулультат в C
        block_multiplication(block_A, block_B, block_C, block_size);

        // сдвиг для A
        int dest_a = (grid_coords[1] - 1 + grid_size) % grid_size;
        int source_a = (grid_coords[1] + 1) % grid_size;
        MPI_Sendrecv_replace(block_A, block_size * block_size, MPI_DOUBLE, dest_a, 30, source_a, 30, comm_row, MPI_STATUS_IGNORE);

        // сдвиг для B
        int dest_b = (grid_coords[0] - 1 + grid_size) % grid_size;
        int source_b = (grid_coords[0] + 1) % grid_size;
        MPI_Sendrecv_replace(block_B, block_size * block_size, MPI_DOUBLE, dest_b, 40, source_b, 40, comm_col, MPI_STATUS_IGNORE);
    }
}

// собирание итогового результата в полную матрицу C
void result_collection(double *matrix_C, double *block_C, int size, int block_size)
{
    // все процессы отправляют свои блоки C нулевому процессу
    if (process_rank != 0)
    {
        MPI_Send(block_C, block_size * block_size, MPI_DOUBLE, 0, 50, MPI_COMM_WORLD);
    }
    // нулевой процесс
    else
    {
        // кладет свой блок C в итоговую матрицу
        for (int i = 0; i < block_size; i++)
            for (int j = 0; j < block_size; j++)
                matrix_C[i * size + j] = block_C[i * block_size + j];

        // принимает блоки С от остальных и раскладывает в итоговой матрице C
        for (int i = 0; i < grid_size; i++)
        {
            for (int j = 0; j < grid_size; j++)
            {
                // ранг процесса отправитела
                int rank_source = i * grid_size + j;
                if (rank_source == 0)
                    continue;

                // получение блока во временный буфер
                double *buf = (double *)malloc(block_size * block_size * sizeof(double));
                MPI_Recv(buf, block_size * block_size, MPI_DOUBLE, rank_source, 50, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                // копирование принятого блока из временного буфера в нужное место в итоговой матрице C
                for (int bi = 0; bi < block_size; bi++)
                    for (int bj = 0; bj < block_size; bj++)
                        matrix_C[(i * block_size + bi) * size + (j * block_size + bj)] = buf[bi * block_size + bj];
                free(buf);
            }
        }
    }
}

// однопоточное умножение матриц A B для проверки Кэннона
/*void serial_multiplication(double *matrix_A, double *matrix_B, double *matrix_C, int size)
{
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
        {
            double sum = 0.0;
            for (int k = 0; k < size; k++)
                sum += matrix_A[i * size + k] * matrix_B[k * size + j];
            matrix_C[i * size + j] = sum;
        }
}*/
void serial_multiplication(double *matrix_A, double *matrix_B, double *matrix_C, int size)
{
    memset(matrix_C, 0, (size_t)size * size * sizeof(double));
    for (int i = 0; i < size; i++)
        for (int k = 0; k < size; k++)
        {
            double a = matrix_A[i * size + k];
            for (int j = 0; j < size; j++)
                matrix_C[i * size + j] += a * matrix_B[k * size + j];
        }
}

int main(int argc, char *argv[])
{
    double *matrix_A = NULL, *matrix_B = NULL, *matrix_C = NULL; // полные матрицы
    double *block_A = NULL, *block_B = NULL, *block_C = NULL;    // блоки
    int size = 0;                                                // размер матрицы
    int block_size = 0;                                          // размер блока
    double start, finish, duration;                              // для замера времени

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &process_count); // число процессов
    MPI_Comm_rank(MPI_COMM_WORLD, &process_rank);  // номер текущего процесса

    if (argc > 1) // размер матрицы через аргумент командной строки
        matrix_size = atoi(argv[1]);

    // проверка что число процессов квадрат
    grid_size = (int)sqrt((double)process_count);
    if (process_count != grid_size * grid_size)
    {
        if (process_rank == 0)
            printf("Число процессов должно быть квадратом\n");
        MPI_Finalize();
        return 1;
    }

    // создание коммуникаторов и инициализация
    create_communicators();
    process_initialization(&matrix_A, &matrix_B, &matrix_C, &block_A, &block_B, &block_C, &size, &block_size);

    // замер старта
    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    // раздача блоков и начальные сдвиги Кэннона
    data_distribution(matrix_A, matrix_B, block_A, block_B, size, block_size);
    // основной цикл алгоритма Кэннона
    cannon_multiplication(block_A, block_B, block_C, block_size);
    // сбор результата на нулевом процессе
    result_collection(matrix_C, block_C, size, block_size);

    // замер финиша
    MPI_Barrier(MPI_COMM_WORLD);
    finish = MPI_Wtime();
    duration = finish - start;

    // второй барьер чтобы процессы не мешали нулевому считать
    // последовательное умножение матриц
    MPI_Barrier(MPI_COMM_WORLD);

    if (process_rank == 0)
    {
        printf("Размер матрицы: %d\nЧисло процессов: %d\n Размер блока: %d\n", size, process_count, block_size);
        printf("Время параллельного Кэннона: %.6f с\n", duration);

        // последовательное умножение
        double *matrix_C_serial = (double *)malloc(size * size * sizeof(double));
        double start_serial = MPI_Wtime();
        serial_multiplication(matrix_A, matrix_B, matrix_C_serial, size);
        double finish_serial = MPI_Wtime();
        double duration_serial = finish_serial - start_serial;

        printf("Время последовательного умножения: %.6f с\n", duration_serial);
        printf("Ускорение: %.4f\n", duration_serial / duration);
        printf("Эффективность: %.4f\n", (duration_serial / duration) / process_count);

        // максимальная погрешность между параллельным и последовательным результатом
        double max_error = 0.0;
        for (int i = 0; i < size * size; i++)
        {
            double e = fabs(matrix_C_serial[i] - matrix_C[i]);
            if (e > max_error)
                max_error = e;
        }
        printf("Максимальная погрешность: %.3e\n", max_error);

        free(matrix_C_serial);
    }

    // освобождение памяти
    free(block_A);
    free(block_B);
    free(block_C);
    if (process_rank == 0)
    {
        free(matrix_A);
        free(matrix_B);
        free(matrix_C);
    }

    MPI_Finalize();
}