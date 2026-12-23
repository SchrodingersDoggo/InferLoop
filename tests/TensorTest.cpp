#include <gtest/gtest.h>
#include "core/tensor.h"
#include <stdexcept>

TEST(TensorTest, StrideCalculation) {
    Tensor t({2, 3, 4});

    EXPECT_EQ(t.getStrides()[0], 12);
    EXPECT_EQ(t.getStrides()[1], 4);
    EXPECT_EQ(t.getStrides()[2], 1);
}

TEST(TensorTest, StrideIndexing) {
    Tensor t({2, 3, 4});

    t({1, 1, 2}) = 42.0f;
    t({1, 2, 3}) = 50.0f;

    EXPECT_FLOAT_EQ(t.getData()[18], 42.0f);
    EXPECT_FLOAT_EQ(t.getData()[23], 50.0f);

    const Tensor& ref = t;

    EXPECT_FLOAT_EQ(ref({1, 1, 2}), 42.0f);
}

TEST(TensorTest, InvalidIndexing) {
    Tensor t({2, 3, 4});

    EXPECT_THROW(t({2, 0, 0}), std::out_of_range);
    EXPECT_THROW(t({-1, 0, 0}), std::out_of_range);
    EXPECT_THROW(t({1, 2}), std::invalid_argument);
}