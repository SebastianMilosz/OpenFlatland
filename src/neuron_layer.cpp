#include "neuron_layer.hpp"

#include <utilities/MathUtilities.h>
#include <utilities/LoggerUtilities.h>

#include <algorithm>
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
NeuronLayer::NeuronLayer( const std::string& name, ObjectNode* parent, const std::string& link ) :
    Object( name, parent ),
    m_rawMin(0.0F),
    m_rawMax(1.0F)
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void NeuronLayer::SetRange(const float rawMin, const float rawMax)
{
    m_rawMin = rawMin;
    m_rawMax = rawMax;
}

/*****************************************************************************/
/**
  * @brief Linear rawMin..rawMax -> 0..1, clamped, same rule as the core ports
 **
******************************************************************************/
float NeuronLayer::Encode(const float value, const float rawMin, const float rawMax)
{
    const float range = rawMax - rawMin;

    if ((range <= 0.0F) || (std::isfinite(value) == false))
    {
        return 0.0F;
    }

    return std::clamp((value - rawMin) / range, 0.0F, 1.0F);
}
