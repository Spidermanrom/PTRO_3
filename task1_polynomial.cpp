#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

const int FIXED_THREADS_1 = 4;
const int FIXED_THREADS_2 = 12;

double nowSeconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

int utf8Length(const std::string& s) {
    int count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) {
            ++count;
        }
    }
    return count;
}

std::string padUtf8(const std::string& s, int width) {
    int len = utf8Length(s);
    if (len >= width) {
        return s + " ";
    }
    return s + std::string(width - len, ' ');
}

// Варіант 6 (Додаток 1):
// C[i] = 0.015 * B[i]^3 - 0.4 * B[i]^2 + 0.25 * B[i] + 1.0
inline double computePolynomialElement(double b) {
    // Швидкий варіант (послідовне множення):
    double b2 = b * b;
    double b3 = b2 * b;
    return 0.015 * b3 - 0.4 * b2 + 0.25 * b + 1.0;

    /*
    // Тестовий варіант зі std::pow():
    return 0.015 * std::pow(b, 3)
         - 0.4 * std::pow(b, 2)
         + 0.25 * b
         + 1.0;
    */
}

int getSafeInt(const std::string& prompt, int minVal, int maxVal) {
    while (true) {
        std::cout << prompt;
        std::string line;
        if (!std::getline(std::cin, line)) {
            std::cin.clear();
            continue;
        }
        std::stringstream ss(line);
        int value = 0;
        char extra = '\0';
        if ((ss >> value) && !(ss >> extra) && value >= minVal && value <= maxVal) {
            return value;
        }
        std::cout << "Помилка! Введіть ціле число від " << minVal << " до " << maxVal << ".\n";
    }
}

void generateRandomArrays(std::vector<double>& A, std::vector<double>& B, int n, unsigned int seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-10.0, 10.0);
    for (int i = 0; i < n; ++i) {
        double rawA = dist(gen);
        double rawB = dist(gen);
        A[i] = std::round(rawA * 100.0) / 100.0;
        B[i] = std::round(rawB * 100.0) / 100.0;
    }
}

double runSequential(const std::vector<double>& B, std::vector<double>& C, int repeats) {
    int n = static_cast<int>(B.size());
    double tStart = nowSeconds();
    for (int r = 0; r < repeats; ++r) {
        for (int i = 0; i < n; ++i) {
            C[i] = computePolynomialElement(B[i]);
        }
    }
    double tEnd = nowSeconds();
    return (tEnd - tStart) / repeats;
}

double runParallel(const std::vector<double>& B, std::vector<double>& C, int numThreads, int repeats,
                   std::vector<double>& threadTimes) {
    int n = static_cast<int>(B.size());
    threadTimes.assign(numThreads, 0.0);

    double tStart = nowSeconds();
    #pragma omp parallel num_threads(numThreads)
    {
        int tid = omp_get_thread_num();
        double localStart = nowSeconds();

        for (int r = 0; r < repeats; ++r) {
            #pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                C[i] = computePolynomialElement(B[i]);
            }
        }

        double localEnd = nowSeconds();
        threadTimes[tid] = (localEnd - localStart) / repeats;
    }
    double tEnd = nowSeconds();
    return (tEnd - tStart) / repeats;
}

double maxDifference(const std::vector<double>& X, const std::vector<double>& Y) {
    double maxDiff = 0.0;
    for (size_t i = 0; i < X.size(); ++i) {
        double diff = std::fabs(X[i] - Y[i]);
        if (diff > maxDiff) {
            maxDiff = diff;
        }
    }
    return maxDiff;
}

void printVerificationSample(const std::vector<double>& A, const std::vector<double>& B,
                             const std::vector<double>& C) {
    int n = static_cast<int>(B.size());
    int limit = (n < 10) ? n : 10;

    std::cout << "\n--- Вивід елементів масивів (перші " << limit << " з " << n << ") ---\n";
    std::cout << std::right;
    std::cout << "  i  |     A[i]     |     B[i]     |     C[i]\n";
    std::cout << "-----+--------------+--------------+-------------\n";
    for (int i = 0; i < limit; ++i) {
        std::cout << std::setw(4) << i << " | "
                  << std::setw(12) << std::fixed << std::setprecision(2) << A[i] << " | "
                  << std::setw(12) << std::fixed << std::setprecision(2) << B[i] << " | "
                  << std::setw(12) << std::fixed << std::setprecision(6) << C[i] << "\n";
    }

    int checkCount = (limit < 2) ? limit : 2;
    std::cout << "\n--- Детальна покрокова перевірка формули Варіанта 6 ---\n";
    std::cout << "Формула: C[i] = 0.015 * B[i]^3 - 0.4 * B[i]^2 + 0.25 * B[i] + 1.0\n";
    for (int i = 0; i < checkCount; ++i) {
        double b = B[i];
        double b2 = b * b;
        double b3 = b2 * b;
        double t1 = 0.015 * b3;
        double t2 = -0.4 * b2;
        double t3 = 0.25 * b;
        double t4 = 1.0;
        double manual = t1 + t2 + t3 + t4;

        std::cout << "\nЕлемент i = " << i << " (B[" << i << "] = " << std::fixed << std::setprecision(2) << b << "):\n";
        std::cout << std::setprecision(6);
        std::cout << "  0.015 * (" << b << ")^3 = " << t1 << "\n";
        std::cout << "  -0.4  * (" << b << ")^2 = " << t2 << "\n";
        std::cout << "  +0.25 * (" << b << ")   = " << t3 << "\n";
        std::cout << "  +1.0              = " << t4 << "\n";
        std::cout << "  Ручний результат  = " << manual << "\n";
        std::cout << "  Значення C[" << i << "]     = " << C[i] << "\n";
    }
}

void runExperiment(int n, int repeats, unsigned int seed, bool showFullVerification) {
    std::vector<double> A(n), B(n), CSeq(n), CPar1(n), CPar2(n);
    generateRandomArrays(A, B, n, seed);

    omp_set_dynamic(0);
    std::vector<double> warmupTimes;
    runSequential(B, CSeq, 1);
    runParallel(B, CPar1, FIXED_THREADS_1, 1, warmupTimes);
    runParallel(B, CPar2, FIXED_THREADS_2, 1, warmupTimes);

    std::vector<double> threadTimes1, threadTimes2;
    double tSeq = runSequential(B, CSeq, repeats);
    double tPar1 = runParallel(B, CPar1, FIXED_THREADS_1, repeats, threadTimes1);
    double tPar2 = runParallel(B, CPar2, FIXED_THREADS_2, repeats, threadTimes2);

    double diff1 = maxDifference(CSeq, CPar1);
    double diff2 = maxDifference(CSeq, CPar2);
    std::string ok1 = (diff1 < 1e-12) ? "OK" : "ПОМИЛКА";
    std::string ok2 = (diff2 < 1e-12) ? "OK" : "ПОМИЛКА";

    double s1 = (tPar1 > 0.0) ? (tSeq / tPar1) : 0.0;
    double s2 = (tPar2 > 0.0) ? (tSeq / tPar2) : 0.0;

    std::cout << "\n======================================================================\n";
    std::cout << "  ЗАВДАННЯ 1 (ВАРІАНТ 6) | РОЗМІР МАСИВІВ N = " << n << "\n";
    std::cout << "======================================================================\n";
    std::cout << padUtf8("Режим виконання", 32)
              << padUtf8("Час (мс)", 16)
              << padUtf8("Прискорення", 16)
              << "Коректність\n";
    std::cout << "----------------------------------------------------------------------\n";

    std::ostringstream t0s, t1s, t2s, sp1, sp2;
    t0s << std::fixed << std::setprecision(4) << (tSeq * 1000.0);
    t1s << std::fixed << std::setprecision(4) << (tPar1 * 1000.0);
    t2s << std::fixed << std::setprecision(4) << (tPar2 * 1000.0);
    sp1 << std::fixed << std::setprecision(2) << s1 << "x";
    sp2 << std::fixed << std::setprecision(2) << s2 << "x";

    std::cout << padUtf8("Послідовний (1 потік)", 32)
              << padUtf8(t0s.str(), 16)
              << padUtf8("1.00x", 16)
              << "Базовий\n";

    std::cout << padUtf8("Паралельний (" + std::to_string(FIXED_THREADS_1) + " потоки)", 32)
              << padUtf8(t1s.str(), 16)
              << padUtf8(sp1.str(), 16)
              << ok1 << "\n";

    std::cout << padUtf8("Паралельний (" + std::to_string(FIXED_THREADS_2) + " потоків)", 32)
              << padUtf8(t2s.str(), 16)
              << padUtf8(sp2.str(), 16)
              << ok2 << "\n\n";

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Вхідні значення:     B[0] = " << B[0] << ", B[1] = " << B[1] << ", B[2] = " << B[2] << "\n";
    std::cout << "Контрольні значення: C[0] = " << CSeq[0] << ", C[1] = " << CSeq[1] << ", C[2] = " << CSeq[2] << "\n";

    if (showFullVerification) {
        printVerificationSample(A, B, CSeq);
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
        std::cout << "\n--- ЗАВДАННЯ 1: ОБЧИСЛЕННЯ ПОЛІНОМА (ВАРІАНТ 6) ---\n";
        std::cout << "1. Ввести розмірність N вручну (10 - 1 000 000)\n";
        std::cout << "2. Провести серію замірів для звіту (N = 10 000, 100 000, 1 000 000)\n";
        std::cout << "3. Режим перевірки коректності (N = 10, вивід C[i] та звірка формули)\n";
        std::cout << "0. Вихід\n";

        int choice = getSafeInt("Ваш вибір: ", 0, 3);
        if (choice == 1) {
            int n = getSafeInt("Введіть розмірність масивів N (10 - 1000000): ", 10, 1000000);
            int reps = (n <= 20) ? 1 : ((n >= 100000) ? 10 : 50);
            runExperiment(n, reps, 42, (n <= 20));
        } else if (choice == 2) {
            runExperiment(10000, 1, 42, false);
            runExperiment(100000, 1, 42, false);
            runExperiment(1000000, 1, 42, false);
        } else if (choice == 3) {
            runExperiment(10, 1, 42, true);
        } else {
            std::cout << "Роботу завершено.\n";
            break;
        }
    }
    return 0;
}
