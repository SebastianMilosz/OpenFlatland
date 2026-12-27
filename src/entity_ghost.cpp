#include "entity_ghost.hpp"

#include <LoggerUtilities.h>

#include <algorithm>

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityGhost::EntityGhost( const std::string& name, int x, int y ) :
    EntityShell( name, x, y ),
    Generation( this, "Generation", 0, codeframe::cPropertyInfo().Kind( codeframe::KIND_NUMBER ).Description("Number of ancestors") ),
    m_NeuronEngine( "NeuronEngine", this ),
    m_scent( this ),
    m_prevEnergy( 0.0F ),
    m_prevEnergyValid( false ),
    m_prevScent( 0.0F ),
    m_prevDamage( 0.0F ),
    m_painScale( 1.0F )
{
    //ctor
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityGhost::EntityGhost(const EntityGhost& other) :
    EntityShell( other ),
    Generation( this, "Generation", 0, codeframe::cPropertyInfo().Kind( codeframe::KIND_NUMBER ).Description("Number of ancestors") ),
    m_NeuronEngine( "NeuronEngine", this ),
    m_scent( this ),
    m_prevEnergy( 0.0F ),
    m_prevEnergyValid( false ),
    m_prevScent( 0.0F ),
    m_prevDamage( 0.0F ),
    m_painScale( 1.0F )
{
    //copy ctor
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityGhost& EntityGhost::operator=(const EntityGhost& rhs)
{
    if (this == &rhs) return *this; // handle self assignment
    //assignment operator
    return *this;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityGhost::PrepareNeuralNetworks()
{
    // Reward is the energy gained since the last step (eating), starting energy is not a reward.
    // A rising scent (getting closer to food) is a small reward too, it links the
    // energy colour seen by vision with moving toward it long before the first meal.
    // Pain is a negative reward: energy drained by hazards since the last step, it
    // weakens what led into the hazard. Other energy use (moving, metabolism) is no pain
    float reward = 0.0F;

    const float scent = m_scent.GetTotal();

    if (Energy().IsInitialized() == true)
    {
        const float energy = (float)Energy().Energy;
        const float damage = Energy().GetDamageTaken();

        if (m_prevEnergyValid == true)
        {
            const float eatReward   = (energy - m_prevEnergy) / REWARD_ENERGY_SCALE;
            const float scentReward = (scent - m_prevScent) * (float)m_scent.RewardGain;
            const float hurt        = std::clamp((damage - m_prevDamage) * (float)Energy().PainGain * m_painScale, 0.0F, 1.0F);
            const float pain        = Energy().WasBitten() ? 1.0F : hurt; // a bite hurts fully

            reward = std::clamp(std::max(eatReward, 0.0F) + std::max(scentReward, 0.0F), 0.0F, 1.0F) - pain;
        }

        m_prevEnergy      = energy;
        m_prevDamage      = damage;
        m_prevEnergyValid = true;
    }

    m_prevScent = scent;

    // Food seeking reflex: scent of both sensors and hunger. Full strength up to half of the
    // full energy, gone at SATED (close to the energy that splits a creature): it moves on
    const float fullEnergy = std::max((float)Energy().FullEnergy, 1.0F);
    const float hunger     = std::clamp((SATED - (float)Energy().Energy / fullEnergy) / (SATED - HUNGRY), 0.0F, 1.0F);
    Motion().SetTaxis(m_scent.GetLeft(), m_scent.GetRight(), hunger);

    m_NeuronEngine.SetReward(reward);
    m_NeuronEngine.SetVisionLength((float)(unsigned int)Vision().RaysSize);
    m_NeuronEngine.Prepare();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityGhost::FinishNeuralNetworks()
{
    m_NeuronEngine.Finish();
}
