#include <benchmark/benchmark.h>
#include "core/Matrix.h"
#include "layers/Linear.h"
#include "ops/ReLU.h"
#include "core/tensor.h"

// Matrix multiplication benchmark
static void BM_MatMul(benchmark::State& state) {
    int n = static_cast<int>(state.range(0));

    Matrix A(n, n);
    Matrix B(n, n);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A(i, j) = 1.5f;
            B(i, j) = 2.5f;
        }
    }

    for (auto _ : state) {
        Matrix C = A * B;

        benchmark::DoNotOptimize(C);
        benchmark::ClobberMemory();
    }
}

BENCHMARK(BM_MatMul)
    ->Arg(16)
    ->Arg(64)
    ->Arg(128)
    ->Arg(256);

// Neural network benchmark
static void BM_ForwardPass(benchmark::State& state) {
    Matrix input(1, 2);
    input(0, 0) = 2;
    input(0, 1) = 3;

    Matrix W1(2, 3);
    W1(0, 0) = 1;
    W1(0, 1) = -1;
    W1(0, 2) = 2;
    W1(1, 0) = 2;
    W1(1, 1) = 1;
    W1(1, 2) = -2;

    Matrix B1(1, 3);
    B1(0, 0) = 1;
    B1(0, 2) = 1;

    Matrix W2(3, 1);
    W2(0, 0) = 2;
    W2(1, 0) = -1;
    W2(2, 0) = 3;

    Matrix B2(1, 1);
    B2(0, 0) = 1;

    Linear layer1(W1, B1);
    Linear layer2(W2, B2);

    for (auto _ : state) {
        Matrix hidden = ReLU(layer1.forward(input));
        Matrix output = layer2.forward(hidden);

        benchmark::DoNotOptimize(output);
        benchmark::ClobberMemory();
    }
}


BENCHMARK(BM_ForwardPass);

static void BM_TensorAddition(benchmark::State& state) {
    int n = static_cast<int>(state.range(0));

    Tensor a({n, n});
    Tensor b({n, n});

    a.fill(2.0f);
    b.fill(3.0f);

    for (auto _ : state) {
        Tensor result = a + b;

        benchmark::DoNotOptimize(result.getData());
        benchmark::ClobberMemory();
    }
}

BENCHMARK(BM_TensorAddition)->Arg(256)->Arg(1024);
