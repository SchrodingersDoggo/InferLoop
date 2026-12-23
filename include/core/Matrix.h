
#ifndef MATRIX_H
#define MATRIX_H

#include <vector>

class Matrix {
private:
    int rows,cols;
    std::vector<float> data;

public:
    Matrix(int r, int c);

    float& operator()(int r, int c);
    const float& operator()(int r, int c) const;

    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;
    Matrix transpose() const;
    Matrix operator*(float scalar) const;
    Matrix hadamard(const Matrix& other) const;
    
    bool operator==(const Matrix& other) const;
    int getRows() const;
    int getCols() const;

    void print() const;
};
Matrix operator*(float
     scalar, const Matrix& other);

#endif
