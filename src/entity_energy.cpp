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
    FullEnergy  ( this, "FullEnergy"  , 1000.0F                     , cPropertyInfo().Kind(KIND_REAL).Description("Energy shown as full (green) on the creature") ),
    PainGain    ( this, "PainGain"    , 0.1F                        , cPropertyInfo().Kind(KIND_REAL).Description("Pain (negative reward) per energy drained by a hazard in one step, 0.1 = 10 energy is full pain") ),
    Predator    ( this, "Predator"    , false                       , cPropertyInfo().Kind(KIND_LOGIC).Description("Hunter: drains energy from the other creatures it touches (gene)") ),
    EnergyVector( this, "EnergyVector", thrust::host_vector<float>(), cPropertyInfo().Kind(KIND_VECTOR_THRUST_HOST, KIND_REAL).Description("EnergyVector"), std::bind(&EntityEnergy::GetConstEnergyVector, this), nullptr, std::bind(&EntityEnergy::GetEnergyVector, this) ),
    PainVector  ( this, "PainVector"  , thrust::host_vector<float>(), cPropertyInfo().Kind(KIND_VECTOR_THRUST_HOST, KIND_REAL).Description("Pain sense 0..1, hazard damage of the last step"), std::bind(&EntityEnergy::GetConstPainVector, this), nullptr, std::bind(&EntityEnergy::GetPainVector, this) ),
    m_energyDataVector(1U, 0.0f),
    m_painDataVector(1U, 0.0F),
    m_initialized(false),
    m_ageSteps(0U),
    m_meals(0U),
    m_energyGained(0.0F),
    m_damageTaken(0.0F),
    m_damageAtSync(0.0F)
{
    //ctor
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityEnergy::AddEnergy(const float energy)
{
    Energy = (float)Energy + energy;
    m_meals++;
    m_energyGained += energy;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float EntityEnergy::Drain(const float energy)
{
    const float taken = std::min(std::max(energy, 0.0F), (float)Energy);

    Energy         = (float)Energy - taken;
    m_damageTaken += taken;

    return taken;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityEnergy::Absorb(const float energy)
{
    Energy          = (float)Energy + std::max(energy, 0.0F);
    m_energyGained += std::max(energy, 0.0F);
    m_preyGained   += std::max(energy, 0.0F);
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
float EntityEnergy::GetFill() const
{
    return std::clamp(Energy.GetConstValue() / std::max(FullEnergy.GetConstValue(), 1.0F), 0.0F, 1.0F);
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
        m_ageSteps++;
    }

    // Network input: fill level 0..1 (hungry .. full), same as the creature colour
    m_energyDataVector[0U] = GetFill();

    // Network input: pain 0..1, hazard damage since the last step (PAIN_FULL is full pain)
    m_painDataVector[0U] = m_bitten ? 1.0F : std::clamp((m_damageTaken - m_damageAtSync) / PAIN_FULL, 0.0F, 1.0F);
    m_damageAtSync       = m_damageTaken;
    m_bitten             = false; // a bite is full pain for one step
}
