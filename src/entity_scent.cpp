#include "entity_scent.hpp"

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityScent::EntityScent(codeframe::ObjectNode* parent) :
    PhysicsBody("Scent", parent),
    ScentVector   ( this, "ScentVector"   , thrust::host_vector<float>(SENSOR_CNT, 0.0F), cPropertyInfo().Kind(KIND_VECTOR_THRUST_HOST, KIND_REAL).Description("Scent at the left and right sensor") ),
    Range         ( this, "Range"         , 150.0F, cPropertyInfo().Kind(KIND_REAL).Description("Distance [px] at which the scent falls to 37%") ),
    RewardGain    ( this, "RewardGain"    , 20.0F , cPropertyInfo().Kind(KIND_REAL).Description("Reward for a rising scent, 0 = only eating is rewarded") ),
    SensorDistance( this, "SensorDistance", 30.0F , cPropertyInfo().Kind(KIND_REAL).Description("Sensor distance from the body center [px]") ),
    SensorAngle   ( this, "SensorAngle"   , 60.0F , cPropertyInfo().Kind(KIND_REAL).Description("Sensor angle from the heading [deg]") )
{
}

/*****************************************************************************/
/**
  * @brief Smell is integrated over time, as in real noses: every sensor
  *        follows the scent of this step with a short lag, a source that
  *        appears, is eaten or goes behind a wall changes the smell smoothly
 **
******************************************************************************/
void EntityScent::SetScent(const float left, const float right)
{
    thrust::host_vector<float>& scent = ScentVector.GetValue();

    if (scent.size() != SENSOR_CNT)
    {
        scent.resize(SENSOR_CNT, 0.0F);
        scent[SENSOR_LEFT]  = left;
        scent[SENSOR_RIGHT] = right;
        return;
    }

    scent[SENSOR_LEFT]  += SMELL_FOLLOW * (left  - scent[SENSOR_LEFT]);
    scent[SENSOR_RIGHT] += SMELL_FOLLOW * (right - scent[SENSOR_RIGHT]);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float EntityScent::GetTotal() const
{
    float total = 0.0F;

    for (const float value : ScentVector.GetConstValue())
    {
        total += value;
    }
    return total;
}

/*****************************************************************************/
/**
  * @brief Scent is calculated by the world, it knows all energy sources
 **
******************************************************************************/
void EntityScent::synchronize( b2Body& body )
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float EntityScent::GetLeft() const
{
    const thrust::host_vector<float>& scent = ScentVector.GetConstValue();
    return (scent.size() == SENSOR_CNT) ? scent[SENSOR_LEFT] : 0.0F;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float EntityScent::GetRight() const
{
    const thrust::host_vector<float>& scent = ScentVector.GetConstValue();
    return (scent.size() == SENSOR_CNT) ? scent[SENSOR_RIGHT] : 0.0F;
}
