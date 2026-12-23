#include "core/Matrix.h"
#include "layers/Linear.h"
#include "ops/ReLU.h"
#include <iostream>
#include <cassert>
#include <cmath>

int main() {
    Matrix input(1, 2);
    input(0, 0) = 2;
    input(0, 1) = 3;

    Matrix weights(2, 3);
    weights(0, 0) = 1;
    weights(0, 1) = -1;
    weights(0, 2) = 2;
    weights(1, 0) = 2;
    weights(1, 1) = 1;
    weights(1, 2) = -2;

    Matrix bias(1, 3);
    bias(0, 0) = 1;
    bias(0, 1) = 0;
    bias(0, 2) = 1;

    // Test Linear layer
    Linear layer(weights, bias);
    Matrix output = layer.forward(input);

    output.print();

    assert(std::fabs(output(0, 0) - 9.0f) < 1e-5f);
    assert(std::fabs(output(0, 1) - 1.0f) < 1e-5f);
    assert(std::fabs(output(0, 2) + 1.0f) < 1e-5f);

    std::cout << "Linear layer test passed!\n";

    // Test ReLU
    Matrix activated = ReLU(output);

    activated.print();

    assert(activated(0, 0) == 9.0f);
    assert(activated(0, 1) == 1.0f);
    assert(activated(0, 2) == 0.0f);

    std::cout << "ReLU test passed!\n";
    Matrix W2(3, 1);

W2(0, 0) = 2;
W2(1, 0) = -1;
W2(2, 0) = 3;

// Second layer bias
Matrix B2(1, 1);

B2(0, 0) = 1;

// Create second Linear layer
Linear layer2(W2, B2);

// Forward propagation
Matrix prediction = layer2.forward(activated);

prediction.print();

assert(std::fabs(prediction(0, 0) - 18.0f) < 1e-5f);

std::cout << "Neural network test passed!\n";

    return 0;
}