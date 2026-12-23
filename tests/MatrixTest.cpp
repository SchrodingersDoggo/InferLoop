#include <gtest/gtest.h>
#include "core/Matrix.h"
#include <stdexcept>

// Addition
TEST(MatrixTest, Addition) {
    Matrix A(1, 1);
    Matrix B(1, 1);

    A(0, 0) = 5.0f;
    B(0, 0) = 3.0f;

    Matrix C = A + B;

    EXPECT_FLOAT_EQ(C(0, 0), 8.0f);
}

// Multiplication
TEST(MatrixTest, Multiplication) {
    Matrix A(2, 2);
    Matrix B(2, 2);

    A(0, 0) = 1;
    A(0, 1) = 2;
    A(1, 0) = 3;
    A(1, 1) = 4;

    B(0, 0) = 5;
    B(0, 1) = 6;
    B(1, 0) = 7;
    B(1, 1) = 8;

    Matrix C = A * B;

    EXPECT_EQ(C.getRows(), 2);
    EXPECT_EQ(C.getCols(), 2);

    EXPECT_FLOAT_EQ(C(0, 0), 19.0f);
    EXPECT_FLOAT_EQ(C(0, 1), 22.0f);
    EXPECT_FLOAT_EQ(C(1, 0), 43.0f);
    EXPECT_FLOAT_EQ(C(1, 1), 50.0f);
}

// Invalid dimensions
TEST(MatrixTest, InvalidDimensions) {
    EXPECT_THROW(Matrix(0, 3), std::invalid_argument);
    EXPECT_THROW(Matrix(-1, 3), std::invalid_argument);
}

// Incompatible multiplication
TEST(MatrixTest, InvalidMultiplication) {
    Matrix A(2, 3);
    Matrix B(2, 2);

    EXPECT_THROW(A * B, std::invalid_argument);
}

// Out-of-bounds access
TEST(MatrixTest, OutOfBounds) {
    Matrix A(2, 2);

    EXPECT_THROW(A(2, 0), std::out_of_range);
    EXPECT_THROW(A(0, 2), std::out_of_range);
    EXPECT_THROW(A(-1, 0), std::out_of_range);
}