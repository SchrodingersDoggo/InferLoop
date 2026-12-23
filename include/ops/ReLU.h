#ifndef RELU_H
#define RELU_H

#include "core/tensor.h"
#include "core/Matrix.h"

Tensor ReLU(const Tensor& input);
Matrix ReLU(const Matrix& input);

#endif