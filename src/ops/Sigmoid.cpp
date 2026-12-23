#include "ops/Sigmoid.h"
#include <cmath>

Tensor Sigmoid(const Tensor& input){
    Tensor result(input.getShape());
    const float* inputData= input.getData();
    float* resultData = result.getData();
    for(size_t i=0;i<input.getSize();i++){
        resultData[i]=1.0/(1.0+std::exp(-inputData[i]));
    }

    return result;
}