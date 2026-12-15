#include "neuron_layer_ray.hpp"

#include <utilities/MathUtilities.h>
#include <utilities/LoggerUtilities.h>

#include <cmath>
#include <iostream>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
NeuronLayerRay::NeuronLayerRay( const std::string& name, ObjectNode* parent, const std::string& link ) :
    NeuronLayer( name, parent, link ),
    Data( this, "Data", thrust::host_vector<RayData>(),
           cPropertyInfo().
           Kind(KIND_VECTOR_THRUST_HOST, KIND_RAY_DATA).
           ReferencePath(link).
           Description("Data")),
    MaxDistance(this, "MaxDistance", 0.0f, cPropertyInfo().Kind( KIND_REAL ).Description("Ray length, encoded as 1"), [this]() -> const float& { return this->m_rawMax; }),
    MinDistance(this, "MinDistance", 0.0f, cPropertyInfo().Kind( KIND_REAL ).Description("Distance encoded as 0")   , [this]() -> const float& { return this->m_rawMin; }),
    MaxFixture (this, "MaxFixture" , 0.0f, cPropertyInfo().Kind( KIND_REAL ).Description("Active energy source")    , []() -> const float& { return FIXTURE_MAX; }),
    MinFixture (this, "MinFixture" , 0.0f, cPropertyInfo().Kind( KIND_REAL ).Description("Nothing or not food")     , []() -> const float& { return FIXTURE_MIN; })
{

}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
uint32_t NeuronLayerRay::size() const
{
    return Data.GetConstValue().size();
}

/*****************************************************************************/
/**
  * @brief Two values per ray: distance by the fixed ray length and the food
  *        signal of the hit object
 **
******************************************************************************/
void NeuronLayerRay::GiveData(thrust::host_vector<float>& vectData)
{
    for (const RayData& ray : Data.GetConstValue())
    {
        vectData.push_back(Encode(ray.Distance, m_rawMin, m_rawMax));
        vectData.push_back(FoodSignal(ray.Fixture));
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
uint32_t NeuronLayerRay::TakeData(thrust::host_vector<float>& vectData, uint32_t vectPos)
{
    return 0U;
}

/*****************************************************************************/
/**
  * @brief Fixed meaning of the hit colour (RGBA integer): green over red and
  *        blue. An active energy source gives 1, a resting one about 0.3,
  *        walls, creatures and a miss give 0
 **
******************************************************************************/
float NeuronLayerRay::FoodSignal(const uint32_t fixture)
{
    const float red   = (float)((fixture >> 24U) & 0xFFU);
    const float green = (float)((fixture >> 16U) & 0xFFU);
    const float blue  = (float)((fixture >>  8U) & 0xFFU);

    return Encode(green - std::fmax(red, blue), FIXTURE_MIN, 255.0F);
}
