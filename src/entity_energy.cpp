#include "entity_energy.hpp"

#include <algorithm>
#include <cmath>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityEnergy::EntityEnergy(codeframe::ObjectNode* parent) :
    PhysicsBody("Energy", parent),
    Energy      ( this, "Energy"      , 0.0F                        , cPropertyInfo().Kind(KIND_REAL).Description("Energy") ),
    Metabolism  ( this, "Metabolism"  , 0.0F                        , cPropertyInfo().Kind(KIND_REAL).Description("Energy used per step for staying alive, 0 = only movement costs energy") ),
    EnergyVector( this, "EnergyVector", thrust::host_vector<float>(), cPropertyInfo().Kind(KIND_VECTOR_THRUST_HOST, KIND_REAL).Description("EnergyVector"), std::bind(&EntityEnergy::GetConstEnergyVector, this), nullptr, std::bind(&EntityEnergy::GetEnergyVector, this) ),
    m_energyDataVector(1U, 0.0f),
    m_initialized(false)
{
    //ctor
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityEnergy::Initialize(const float initialEnergy)
{
    if ((float)Energy <= 0.0F)
    {
        Energy = initialEnergy;
    }
    m_initialized = true;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EntityEnergy::IsDepleted() const
{
    return m_initialized && ((float)Energy <= 0.0F);
}


/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
const thrust::host_vector<float>& EntityEnergy::GetConstEnergyVector() const
{
    return m_energyDataVector;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
thrust::host_vector<float>& EntityEnergy::GetEnergyVector()
{
    return m_energyDataVector;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityEnergy::synchronize(b2Body& body)
{
    if (m_initialized == true)
    {
        Energy = std::max((float)Energy - (float)Metabolism, 0.0F);
    }

    m_energyDataVector[0U] = (float)Energy;
}
