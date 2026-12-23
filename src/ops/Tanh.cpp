#include "ops/Tanh.h"
#include <cmath>


Tensor Tanh(const Tensor& input){
    Tensor result(input.getShape());

    const float* inputData= input.getData();
    float* resultData= result.getData();

    for(size_t i=0;i<input.getSize();i++){
        resultData[i]= std::tanh(inputData[i]);
    }

    return result;
}