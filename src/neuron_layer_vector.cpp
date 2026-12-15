#include "neuron_layer_vector.hpp"

#include <utilities/MathUtilities.h>
#include <utilities/LoggerUtilities.h>

#include <cmath>
#include <iostream>
#include <random>
#include <chrono>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
NeuronLayerVector::NeuronLayerVector( const std::string& name, ObjectNode* parent, const std::string& link ) :
    NeuronLayer( name, parent, link ),
    Data( this, "Data", thrust::host_vector<float>(),
           cPropertyInfo().
           Kind(KIND_VECTOR_THRUST_HOST, KIND_REAL).
          ReferencePath(link).
           Description("Data")),
    Max(this, "Max", 0.0f, cPropertyInfo().Kind( KIND_REAL ).Description("Fixed raw value encoded as 1"), [this]() -> const float& { return this->m_rawMax; }),
    Min(this, "Min", 0.0f, cPropertyInfo().Kind( KIND_REAL ).Description("Fixed raw value encoded as 0"), [this]() -> const float& { return this->m_rawMin; })
{

}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
uint32_t NeuronLayerVector::size() const
{
    return Data.GetConstValue().size();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void NeuronLayerVector::GiveData(thrust::host_vector<float>& vectData)
{
    // Fixed range, an exported brain can be fed outside the sandbox with the same rule
    for (const float value : Data.GetConstValue())
    {
        vectData.push_back(Encode(value, m_rawMin, m_rawMax));
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
uint32_t NeuronLayerVector::TakeData(thrust::host_vector<float>& vectData, uint32_t vectPos)
{
    thrust::host_vector<float>& internalVector = Data.GetValue();

    // Outputs are spike rates 0..1, copied without rescaling so each keeps its meaning
    for (uint32_t n = 0U; (n < internalVector.size()) && ((vectPos + n) < vectData.size()); n++)
    {
        internalVector[n] = vectData[vectPos + n];
    }

    return internalVector.size();
}
