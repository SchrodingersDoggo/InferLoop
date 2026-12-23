#include "ops/ReLU.h"

Tensor ReLU(const Tensor& input){
    Tensor result(input.getShape());

    const float* inputData= input.getData();
    float* resultData= result.getData();

    for(size_t i=0;i<input.getSize();i++){
        resultData[i]= inputData[i]>0.0?inputData[i]:0.0;
    }

    return result;
}

Matrix ReLU(const Matrix& input){
    Matrix result(input.getRows(),input.getCols());

    for(int i=0;i<input.getRows();i++){
        for(int j=0;j<input.getCols();j++){
            result(i,j)=input(i,j)>0.0f?input(i,j):0.0f;
        }
    }
    return result;
}