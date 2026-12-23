#ifndef LINEAR_H
#define LINEAR_H

#include "core/Matrix.h"

class Linear{
private:
    Matrix weights;
    Matrix bias;
public:
    Linear(const Matrix& weights, const Matrix& bias );

    Matrix forward(const Matrix& input) const;

};

#endif