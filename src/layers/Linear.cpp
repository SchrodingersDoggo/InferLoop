#include "layers/Linear.h"
#include <stdexcept>

Linear::Linear(const Matrix& weights, const Matrix& bias)
    :weights(weights),bias(bias)
    {
        if(bias.getRows()!=1 || bias.getCols()!=weights.getCols()){
            throw std::invalid_argument("Invalid bias direction");
        }

}

Matrix Linear::forward(const Matrix& input) const{
    if(input.getRows()!=1 || input.getCols()!=weights.getRows()){
        throw std::invalid_argument("Invalid input dimension");
    }

    return input*weights+bias;
}
