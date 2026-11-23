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
    Max(this, "Max", 0.0f, cPropertyInfo().Kind( KIND_REAL ).Description("Max"), [this]() -> const float& { return this->m_Max; }),
    Min(this, "Min", 0.0f, cPropertyInfo().Kind( KIND_REAL ).Description("Min"), [this]() -> const float& { return this->m_Min; }),
    m_Max(std::numeric_limits<float>::lowest()),
    m_Min(std::numeric_limits<float>::max())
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
    const thrust::host_vector<float>& internalVector = Data.GetConstValue();

    // Range is tracked over time, a single value (e.g. energy) has no range within one step
    for (const float value : internalVector)
    {
        m_Min = std::fmin(m_Min, value);
        m_Max = std::fmax(m_Max, value);
    }

    const float range = m_Max - m_Min;

    for (const float value : internalVector)
    {
        vectData.push_back((range > 0.0F) ? ((value - m_Min) / range) : 0.0F);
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
        const float value = vectData[vectPos + n];

        internalVector[n] = value;
        m_Min = std::fmin(m_Min, value);
        m_Max = std::fmax(m_Max, value);
    }

    return internalVector.size();
}
