#include "core/Matrix.h"

#include <iostream>
#include <stdexcept>
#include <cmath>

using namespace std;

// Constructor

int validateDimension(int value){
    if(value<=0){
        throw invalid_argument("Dimensions must be positive");
    }
    return value;
}
Matrix::Matrix(int r, int c): rows(validateDimension(r)),cols(validateDimension(c)),data(static_cast<std::size_t>(rows)*cols,0.0f){

    

}

// Mutable indexing
float& Matrix::operator()(int r, int c) {
    if (r<0||r>=rows || c<0 || c>=cols) {
        throw out_of_range("Matrix index out of bounds");
    }

    return data.at(static_cast<std::size_t>(r)*cols+c);
}

// Const indexing
const float& Matrix::operator()(int r, int c) const {
    if (r<0|| r>=rows||c<0||c>=cols) {
        throw out_of_range("Matrix index out of bounds");
    }

    return data.at(static_cast<std::size_t>(r)*cols+c);
}

// Addition
Matrix Matrix::operator+(const Matrix& other) const {
    if (rows!=other.rows||cols!=other.cols) {
        throw invalid_argument(
            "Matrix dimensions must match for addition"
        );
    }

    Matrix result(rows, cols);

    for(int i=0;i<rows;i++) {
        for(int j=0;j<cols;j++) {
            result(i, j) =data[i*cols+j]+ other.data[i*cols+j];
        }
    }

    return result;
}

// Subtraction
Matrix Matrix::operator-(const Matrix& other) const {
    if (rows!=other.rows||cols!=other.cols) {
        throw invalid_argument(
            "Matrix dimensions must match for subtraction"
        );
    }

    Matrix result(rows,cols);

    for (int i=0;i<rows;i++) {
        for (int j=0;j<cols;j++) {
            result(i, j)=data[i*cols+j]-other.data[i*cols+j];
        }
    }

    return result;
}

// Multiplication
Matrix Matrix::operator*(const Matrix& other) const {
    if (cols != other.rows) {
        throw invalid_argument(
            "Incompatible dimensions for multiplication"
        );
    }

    Matrix result(rows, other.cols);

    for (int i=0;i<rows;i++) {
        for (int j=0;j<other.cols;j++) {
            for (int k=0;k<cols;k++) {
                result(i, j)+=data[i*cols+k]*other.data[k*other.cols+j];
            }
        }
    }

    return result;
}

//scalar multiplication
Matrix Matrix::operator*(float scalar) const{
    Matrix result(rows,cols);
    for(int i=0;i<rows;i++){
        for(int j=0;j<cols;j++){
            result(i,j)=data[i*cols+j]*scalar;
        }
    }
    return result;
}

Matrix operator*(float scalar, const Matrix& other){
    return other*scalar;
}

//equality
bool Matrix::operator==(const Matrix &other) const{
    if(rows!=other.rows || cols!=other.cols){
        return false;
    }

    constexpr float epsilon = 1e-5f;

    for(int i=0;i<rows;i++){
        for(int j=0;j<cols;j++){
            if(std::fabs(data[i*cols+j]-other.data[i*cols+j])>epsilon){
                return false;
            }
            
        }
    }
    return true;
}

// Getters
int Matrix::getRows() const {
    return rows;
}

int Matrix::getCols() const {
    return cols;
}



Matrix Matrix::transpose() const{
    Matrix result(cols,rows);
    for(int i=0;i<rows;i++){
        for(int j=0;j<cols;j++){
            result(j,i)=data[i*cols+j];
        }
    }
    return result;
}

Matrix Matrix::hadamard(const Matrix& other) const{
    if(rows!=other.rows || cols != other.cols){
        throw invalid_argument("Matrix dimensions must match for Hadamard mutliplication");
    }

    Matrix result(rows,cols);
    for(int i=0;i<rows;i++){
        for(int j=0;j<cols;j++){
            result(i,j)= (*this)(i,j)*other(i,j);
        }
    }

    return result;
}

// Print
void Matrix::print() const {
    for (int i=0;i<rows;i++) {
        for (int j=0;j<cols;j++) {
            cout <<data[i*cols+j]<< " ";
        }

        cout<<'\n';
    }
}
