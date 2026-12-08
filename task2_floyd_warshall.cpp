#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

const int INF = 1000000000;
const int FIXED_THREADS_1 = 4;
const int FIXED_THREADS_2 = 12;

using Matrix = std::vector<std::vector<int>>;

int getSafeInt(const std::string& prompt, int minVal, int maxVal) {
    while (true) {
        std::cout << prompt;
        std::string line;
        if (!std::getline(std::cin, line)) { std::cin.clear(); continue; }
        std::stringstream ss(line);
        int val = 0;
        char extra = '\0';
        if ((ss >> val) && !(ss >> extra) && val >= minVal && val <= maxVal) return val;
        std::cout << "Помилка! Введіть ціле число від " << minVal << " до " << maxVal << ".\n";
    }
}

Matrix initNextMatrix(const Matrix& w) {
    int n = static_cast<int>(w.size());
    Matrix nxt(n, std::vector<int>(n, -1));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (i == j) nxt[i][j] = i;
            else if (w[i][j] < INF) nxt[i][j] = j;
    return nxt;
}

double runFloydSequential(const Matrix& w, Matrix& dist, Matrix& nxt) {
    int n = static_cast<int>(w.size());
    dist = w;
    nxt = initNextMatrix(w);
    std::vector<int> rowK(n);

    double tStart = omp_get_wtime();
    for (int k = 0; k < n; ++k) {
        rowK = dist[k];
        for (int i = 0; i < n; ++i) {
            int dik = dist[i][k], next_ik = nxt[i][k];
            if (dik >= INF) continue;
            for (int j = 0; j < n; ++j) {
                int dkj = rowK[j];
                if (dkj < INF && dik + dkj < dist[i][j]) {
                    dist[i][j] = dik + dkj;
                    nxt[i][j] = next_ik;
                }
            }
        }
    }
    return omp_get_wtime() - tStart;
}

double runFloydParallel(const Matrix& w, Matrix& dist, Matrix& nxt, int numThreads,
                        std::vector<double>& threadTimes) {
    int n = static_cast<int>(w.size());
    dist = w;
    nxt = initNextMatrix(w);
    threadTimes.assign(numThreads, 0.0);
    std::vector<int> rowK(n);

    double totalStart = omp_get_wtime();
    #pragma omp parallel num_threads(numThreads)
    {
        int tid = omp_get_thread_num();
        double tLocalStart = omp_get_wtime();

        for (int k = 0; k < n; ++k) {
            #pragma omp single
            { rowK = dist[k]; }

            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                int dik = dist[i][k], next_ik = nxt[i][k];
                if (dik < INF) {
                    for (int j = 0; j < n; ++j) {
                        int dkj = rowK[j];
                        if (dkj < INF && dik + dkj < dist[i][j]) {
                            dist[i][j] = dik + dkj;
                            nxt[i][j] = next_ik;
                        }
                    }
                }
            } 
        }
        threadTimes[tid] = omp_get_wtime() - tLocalStart;
    }
    return omp_get_wtime() - totalStart;
}

bool reconstructPath(int start, int end, const Matrix& nxt, std::vector<int>& path, bool& hasCycle) {
    path.clear();
    hasCycle = false;
    if (nxt[start][end] == -1) return false;

    std::vector<bool> visited(nxt.size(), false);
    int curr = start;
    path.push_back(curr);
    visited[curr] = true;

    while (curr != end) {
        int nextNode = nxt[curr][end];
        if (nextNode == -1) { path.clear(); return false; }
        if (visited[nextNode]) { path.push_back(nextNode); hasCycle = true; return true; }
        visited[nextNode] = true;
        curr = nextNode;
        path.push_back(curr);
    }
    return true;
}

void printMatrix(const Matrix& mat, const std::string& title, bool isNext = false) {
    int n = static_cast<int>(mat.size());
    int limit = (n > 15) ? 10 : n;
    std::cout << "\n[" << title;
    if (n > 15) std::cout << " (фрагмент " << limit << "x" << limit << " з " << n << "x" << n << ")";
    std::cout << "]:\n      ";

    for (int j = 0; j < limit; ++j)
        std::cout << std::left << std::setw(6) << ("[" + std::to_string(j + 1) + " ]");
    std::cout << "\n";

    for (int i = 0; i < limit; ++i) {
        std::cout << std::left << std::setw(6) << ("[" + std::to_string(i + 1) + " ]");
        for (int j = 0; j < limit; ++j) {
            if (isNext) {
                if (mat[i][j] == -1) std::cout << std::left << std::setw(6) << "-";
                else std::cout << std::left << std::setw(6) << (mat[i][j] + 1);
            } else {
                if (mat[i][j] >= INF) std::cout << std::left << std::setw(6) << "inf";
                else std::cout << std::left << std::setw(6) << mat[i][j];
            }
        }
        std::cout << "\n";
    }
}

Matrix getAppendix2Test(int num) {
    const int I = INF;
    switch (num) {
        case 1:  return {{0,I,I,I,I,I,I},{1,0,-1,5,I,I,I},{2,4,0,3,I,-2,6},{7,8,-4,0,I,I,I},{I,10,I,11,0,I,9},{12,I,13,I,14,0,I},{-5,15,I,-6,I,16,0}};
        case 2:  return {{0,I,1,I,3,I,4},{I,0,I,5,I,I,I},{2,I,0,I,I,-2,6},{7,8,I,0,I,I,I},{I,10,I,11,0,I,9},{12,I,13,I,I,0,I},{-3,14,I,-1,I,I,0}};
        case 3:  return {{0,I,1,I,15,I,I},{I,0,-1,3,I,4,I},{2,I,0,-2,I,I,6},{7,8,5,0,I,I,I},{I,10,I,11,0,I,9},{12,I,13,I,14,0,I},{15,I,I,-6,I,-3,0}};
        case 4:  return {{0,I,1,I,3,I,4},{2,0,I,5,I,I,I},{-2,I,0,I,I,-2,6},{I,8,I,0,I,I,I},{I,I,I,7,0,I,9},{11,I,12,I,I,0,I},{I,-4,I,-1,I,10,0}};
        case 5:  return {{0,1,2,7,I,12,I},{I,0,-1,5,I,I,I},{I,I,0,3,I,4,6},{I,8,-4,0,I,I,I},{I,10,I,11,0,I,9},{I,I,13,I,14,0,I},{-5,15,I,-6,I,16,0}};
        case 7:  return {{0,I,I,I,I,I,I},{I,0,5,I,I,I,I},{2,I,0,I,I,-2,6},{7,8,I,0,I,I,I},{I,10,I,I,0,I,9},{12,I,13,I,I,0,I},{-5,15,I,-6,I,I,0}};
        case 8:  return {{0,I,1,I,3,I,4},{I,0,I,I,I,I,I},{2,I,0,I,I,-2,6},{7,8,I,0,I,I,I},{I,10,I,11,0,I,9},{I,I,I,I,I,0,I},{-3,14,I,-1,I,I,0}};
        case 9:  return {{0,I,1,I,3,I,4},{I,0,2,5,I,7,I},{I,12,0,I,I,-2,6},{I,8,I,0,13,I,I},{I,10,I,11,0,-3,9},{I,I,I,I,I,0,I},{I,14,I,-1,I,I,0}};
        case 10: return {{0,I,I,I,3,I,4},{I,0,-1,I,I,I,I},{2,5,0,I,8,-2,6},{7,I,12,0,I,11,I},{I,1,I,10,0,I,9},{I,I,I,-4,I,0,I},{8,I,-3,10,I,I,0}};
        default: return {{0,2,-5,I,I,I,4},{1,0,I,5,I,I,I},{3,I,0,I,I,-2,6},{7,8,I,0,I,I,-4},{I,-1,I,11,0,I,9},{10,I,12,I,I,0,I},{-3,I,I,I,I,I,0}}; 
    }
}

Matrix inputManualMatrix() {
    int n = getSafeInt("\nВведіть кількість вершин графа (2 - 12): ", 2, 12);
    std::cout << "Введіть " << n << " рядків по " << n << " значень (числа або 'inf'):\n";
    Matrix mat(n, std::vector<int>(n, INF));
    for (int i = 0; i < n; ++i) {
        while (true) {
            std::cout << "Рядок " << (i + 1) << ": ";
            std::string line, tok;
            std::getline(std::cin, line);
            std::stringstream ss(line);
            std::vector<std::string> tokens;
            while (ss >> tok) tokens.push_back(tok);
            if (static_cast<int>(tokens.size()) != n) {
                std::cout << "Помилка! Потрібно рівно " << n << " значень.\n";
                continue;
            }
            bool ok = true;
            for (int j = 0; j < n; ++j) {
                if (tokens[j] == "inf" || tokens[j] == "INF" || tokens[j] == "-") {
                    mat[i][j] = INF;
                } else {
                    std::stringstream vs(tokens[j]);
                    int v = 0; char ex = '\0';
                    if ((vs >> v) && !(vs >> ex)) mat[i][j] = v;
                    else { std::cout << "Помилка в елементі '" << tokens[j] << "'.\n"; ok = false; break; }
                }
            }
            if (ok) break;
        }
    }
    return mat;
}

Matrix generateRandomGraph(int n, unsigned int seed = 42) {
    Matrix mat(n, std::vector<int>(n, INF));
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> prob(1, 100), weight(1, 50);
    for (int i = 0; i < n; ++i) {
        mat[i][i] = 0;
        for (int j = 0; j < n; ++j)
            if (i != j && prob(gen) <= 60) mat[i][j] = weight(gen);
    }
    return mat;
}

void runFloydWorkflow(const Matrix& input, const std::string& title) {
    int n = static_cast<int>(input.size());
    std::cout << "\n======================================================================\n";
    std::cout << "  АЛГОРИТМ ФЛОЙДА-УОРШЕЛЛА: " << title << " (" << n << " вершин)\n";
    std::cout << "======================================================================\n";
    printMatrix(input, "Вхідна матриця відстаней W");

    omp_set_dynamic(0);
    Matrix dSeq, nSeq, dPar1, nPar1, dPar2, nPar2;
    std::vector<double> th1, th2;

    double tSeq = runFloydSequential(input, dSeq, nSeq);
    double tPar1 = runFloydParallel(input, dPar1, nPar1, FIXED_THREADS_1, th1);
    double tPar2 = runFloydParallel(input, dPar2, nPar2, FIXED_THREADS_2, th2);

    auto printParBlock = [&](int num, int thr, double tPar, const std::vector<double>& th, bool ok) {
        double sp = (tPar > 0.0) ? (tSeq / tPar) : 0.0;
        std::cout << "\n" << num << ". Паралельна версія (" << thr << (thr == 4 ? " потоки):       " : " потоків):     ")
                  << std::fixed << std::setprecision(4) << (tPar * 1000.0)
                  << " мс (Прискорення: " << std::setprecision(2) << sp << "x, Статус: "
                  << (ok ? "OK" : "ПОМИЛКА") << ")\n" << std::setprecision(4);
        for (int i = 0; i < thr; ++i)
            std::cout << "  • Потік " << i << ": " << (th[i] * 1000.0) << " мс\n";
    };

    std::cout << "\n[ЗАМІРИ ЧАСУ ВИКОНАННЯ]:\n";
    std::cout << "1. Послідовна версія (основний потік): " << std::fixed << std::setprecision(4)
              << (tSeq * 1000.0) << " мс (1.00x)\n";
    printParBlock(2, FIXED_THREADS_1, tPar1, th1, (dSeq == dPar1));
    printParBlock(3, FIXED_THREADS_2, tPar2, th2, (dSeq == dPar2));

    std::vector<int> neg;
    for (int i = 0; i < n; ++i) if (dSeq[i][i] < 0) neg.push_back(i + 1);
    if (!neg.empty()) {
        std::cout << "\n[Увага]: У графі виявлено від'ємні цикли через вершини:";
        for (int v : neg) std::cout << " " << v;
        std::cout << "\n";
    }

    while (true) {
        std::cout << "\n1. Вивести матриці D (відстаней) та Next (шляхів) для всіх пар\n";
        std::cout << "2. Знайти найкоротший шлях для обраної пари (u -> v)\n";
        std::cout << "0. Назад\n";
        int mode = getSafeInt("Вибір: ", 0, 2);
        if (mode == 0) break;
        if (mode == 1) {
            printMatrix(dPar1, "МАТРИЦЯ МІНІМАЛЬНИХ ВІДСТАНЕЙ D");
            printMatrix(nPar1, "МАТРИЦЯ НАСТУПНИХ ПЕРЕХОДІВ NEXT", true);
        } else {
            int u = getSafeInt("Початкова вершина u (1 - " + std::to_string(n) + "): ", 1, n);
            int v = getSafeInt("Кінцева вершина v (1 - " + std::to_string(n) + "): ", 1, n);
            if (dSeq[u - 1][v - 1] >= INF) {
                std::cout << "\n[МАРШРУТ]: Шляху між " << u << " та " << v << " не існує (inf).\n";
            } else {
                std::vector<int> path;
                bool cyc = false;
                reconstructPath(u - 1, v - 1, nSeq, path, cyc);
                std::cout << "\n[МАРШРУТ]: Відстань = " << dSeq[u - 1][v - 1] << " | Шлях: ";
                for (size_t i = 0; i < path.size(); ++i)
                    std::cout << (i ? " -> " : "") << (path[i] + 1);
                if (cyc) std::cout << " (УВАГА: на маршруті від'ємний цикл!)";
                std::cout << "\n";
            }
        }
    }
}

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
#endif
    std::cout << "======================================================================\n";
    std::cout << "  ЛАБОРАТОРНА РОБОТА №3: ПАРАЛЕЛІЗАЦІЯ ОБЧИСЛЕНЬ З OPENMP (C++)\n";
    std::cout << "  Варіант 6 | Потоки для порівняння: " << FIXED_THREADS_1 << " та " << FIXED_THREADS_2
              << " | CPU потоків: " << omp_get_max_threads() << "\n";
    std::cout << "======================================================================\n";

    while (true) {
        std::cout << "\n--- ЗАВДАННЯ 2: АЛГОРИТМ ФЛОЙДА-УОРШЕЛЛА (OPENMP) ---\n";
        std::cout << "1. Тест 6 (Додаток 2 - основний варіант)\n";
        std::cout << "2. Обрати будь-який Тест (1-10) з Додатку 2\n";
        std::cout << "3. Ввести власну матрицю вручну\n";
        std::cout << "4. Бенчмарк продуктивності на великому графі (N = 600 вершин)\n";
        std::cout << "0. Вихід\n";

        int ch = getSafeInt("Ваш вибір: ", 0, 4);
        if (ch == 0) { std::cout << "Роботу завершено.\n"; break; }
        if (ch == 1) runFloydWorkflow(getAppendix2Test(6), "Додаток 2: Тест 6");
        else if (ch == 2) {
            int t = getSafeInt("Номер тесту (1-10): ", 1, 10);
            runFloydWorkflow(getAppendix2Test(t), "Додаток 2: Тест " + std::to_string(t));
        } else if (ch == 3) runFloydWorkflow(inputManualMatrix(), "Власна матриця");
        else runFloydWorkflow(generateRandomGraph(600), "Бенчмарк (Випадковий граф)");
    }
    return 0;
}
