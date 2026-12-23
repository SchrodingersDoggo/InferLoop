#include "ops/ReLUDerivative.h"


Tensor ReLUDerivative(const Tensor& input){
    Tensor result(input.getShape());

    const const float* inputData= input.getData();
    float* resultData=result.getData();
    
    for(size_t i=0;i<input.getSize();i++){
        resultData[i]= inputData[i]> 0.0 ? 1.0 :0.0;
    }
    return result;
}