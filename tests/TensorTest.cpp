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

TEST(TensorTest, BroadcastAddition) {
    Tensor a({2, 3});
    Tensor b({3});

    a.fill(2.0f);

    b({0}) = 10.0f;
    b({1}) = 20.0f;
    b({2}) = 30.0f;

    Tensor result = a + b;

    EXPECT_EQ(result.getShape(), (std::vector<int>{2, 3}));

    EXPECT_FLOAT_EQ(result({0, 0}), 12.0f);
    EXPECT_FLOAT_EQ(result({0, 1}), 22.0f);
    EXPECT_FLOAT_EQ(result({0, 2}), 32.0f);
    EXPECT_FLOAT_EQ(result({1, 0}), 12.0f);
    EXPECT_FLOAT_EQ(result({1, 1}), 22.0f);
    EXPECT_FLOAT_EQ(result({1, 2}), 32.0f);
}

TEST(TensorTest, MultiAxisBroadcasting) {
    Tensor a({2, 1});
    Tensor b({1, 3});

    a({0, 0}) = 1;
    a({1, 0}) = 2;

    b({0, 0}) = 10;
    b({0, 1}) = 20;
    b({0, 2}) = 30;

    Tensor result = a + b;

    EXPECT_EQ(result.getShape(), (std::vector<int>{2, 3}));

    EXPECT_FLOAT_EQ(result({0, 0}), 11);
    EXPECT_FLOAT_EQ(result({0, 1}), 21);
    EXPECT_FLOAT_EQ(result({0, 2}), 31);
    EXPECT_FLOAT_EQ(result({1, 0}), 12);
    EXPECT_FLOAT_EQ(result({1, 1}), 22);
    EXPECT_FLOAT_EQ(result({1, 2}), 32);
}

TEST(TensorTest, InvalidBroadcasting) {
    Tensor a({2, 3});
    Tensor b({2, 4});

    EXPECT_THROW(a + b, std::invalid_argument);
}

TEST(TensorTest, BroadcastSubtraction) {
    Tensor a({2, 3});
    Tensor b({3});

    a.fill(10.0f);

    b({0}) = 1;
    b({1}) = 2;
    b({2}) = 3;

    Tensor result = a - b;

    EXPECT_EQ(result.getShape(), (std::vector<int>{2, 3}));

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            EXPECT_FLOAT_EQ(result({i, j}), 9.0f - j);
        }
    }
}

TEST(TensorTest, BroadcastHadamard) {
    Tensor a({2, 3});
    Tensor b({3});

    a.fill(2.0f);

    b({0}) = 1;
    b({1}) = 2;
    b({2}) = 3;

    Tensor result = a.hadamard(b);

    EXPECT_EQ(result.getShape(), (std::vector<int>{2, 3}));

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            EXPECT_FLOAT_EQ(result({i, j}), 2.0f * (j + 1));
        }
    }
}

TEST(TensorTest, BroadcastRankThree) {
    Tensor a({2, 3, 4});
    Tensor b({4});

    a.fill(2.0f);

    for (int i = 0; i < 4; i++) {
        b({i}) = i + 1;
    }

    Tensor result = a + b;

    EXPECT_EQ(result.getShape(), (std::vector<int>{2, 3, 4}));

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 4; k++) {
                EXPECT_FLOAT_EQ(result({i, j, k}), 3.0f + k);
            }
        }
    }
}

TEST(TensorTest, IdenticalShapeOperations) {
    Tensor a({2, 3});
    Tensor b({2, 3});

    a.fill(10.0f);
    b.fill(3.0f);

    Tensor sum = a + b;
    Tensor diff = a - b;
    Tensor prod = a.hadamard(b);

    for (size_t i = 0; i < a.getSize(); i++) {
        EXPECT_FLOAT_EQ(sum.getData()[i], 13.0f);
        EXPECT_FLOAT_EQ(diff.getData()[i], 7.0f);
        EXPECT_FLOAT_EQ(prod.getData()[i], 30.0f);
    }
}