#include <gtest/gtest.h>
#include "layers/Linear.h"
#include <stdexcept>

TEST(LinearTest, Forward) {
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

    Linear layer(weights, bias);
    Matrix output = layer.forward(input);

    ASSERT_EQ(output.getRows(), 1);
    ASSERT_EQ(output.getCols(), 3);

    EXPECT_FLOAT_EQ(output(0, 0), 9.0f);
    EXPECT_FLOAT_EQ(output(0, 1), 1.0f);
    EXPECT_FLOAT_EQ(output(0, 2), -1.0f);
}

TEST(LinearTest, InvalidBias) {
    Matrix weights(2, 3);
    Matrix bias(1, 2);

    EXPECT_THROW(Linear(weights, bias),
                 std::invalid_argument);
}

TEST(LinearTest, InvalidInput) {
    Matrix weights(2, 3);
    Matrix bias(1, 3);
    Matrix input(1, 4);

    Linear layer(weights, bias);

    EXPECT_THROW(layer.forward(input),
                 std::invalid_argument);
}

TEST(LinearTest, UnsupportedBatchSize) {
    Matrix weights(2, 3);
    Matrix bias(1, 3);
    Matrix input(2, 2);

    Linear layer(weights, bias);

    EXPECT_THROW(layer.forward(input),
                 std::invalid_argument);
}