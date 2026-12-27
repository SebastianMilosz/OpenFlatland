#include "environment_fauna.hpp"
#include "environment_flora.hpp"
#include "environment_zones.hpp"
#include "world.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnvironmentFauna::EnvironmentFauna( const std::string& name, ObjectNode* parent ) :
    Object( name, parent ),
    Enabled    ( this, "Enabled"    , true  , cPropertyInfo().Kind( KIND_LOGIC  ).Description("Critters live, graze, run and multiply") ),
    MinCritters( this, "MinCritters", 10    , cPropertyInfo().Kind( KIND_NUMBER ).Description("Below this, new critters appear at random places inside the zones") ),
    MaxCritters( this, "MaxCritters", 40    , cPropertyInfo().Kind( KIND_NUMBER ).Description("No critter is born above this") ),
    Meal       ( this, "Meal"       , 300.0F, cPropertyInfo().Kind( KIND_REAL   ).Description("Energy of a caught critter, multiplied by the food factor of its zone") ),
    BirthEnergy( this, "BirthEnergy", 150.0F, cPropertyInfo().Kind( KIND_REAL   ).Description("Energy of a new critter") ),
    BreedEnergy( this, "BreedEnergy", 400.0F, cPropertyInfo().Kind( KIND_REAL   ).Description("A critter with this energy splits in two") ),
    Hunger     ( this, "Hunger"     , 0.05F , cPropertyInfo().Kind( KIND_REAL   ).Description("Energy a critter uses per step, it starves at 0") ),
    WanderSpeed( this, "WanderSpeed", 0.5F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Speed while wandering and grazing [m/s]") ),
    FleeSpeed  ( this, "FleeSpeed"  , 1.7F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Speed when running from a creature [m/s], creatures run 2") ),
    FleeRadius ( this, "FleeRadius" , 90    , cPropertyInfo().Kind( KIND_NUMBER ).Description("A creature closer than this [px] makes it run") ),
    SightRadius( this, "SightRadius", 150   , cPropertyInfo().Kind( KIND_NUMBER ).Description("A hungry critter goes to fruit closer than this [px]") ),
    m_generator( (uint32_t)std::chrono::system_clock::now().time_since_epoch().count() )
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentFauna::SetSources( const World* world, const EnvironmentZones* zones, const EnvironmentFlora* flora )
{
    m_world = world;
    m_zones = zones;
    m_flora = flora;
}

/*****************************************************************************/
/**
  * @brief New critter at a free place, false when the place is taken
 **
******************************************************************************/
bool EnvironmentFauna::Spawn( const sf::Vector2f& position, const float energy )
{
    if (((const World*)nullptr != m_world) && (m_world->IsFree( position.x, position.y, Critter::RADIUS + 2.0F ) == false))
    {
        return false;
    }

    smart_ptr<Critter> critter = smart_ptr<Critter>( new Critter( "critter", position, energy ) );

    m_critters.push_back( critter );
    signalElementAdd.Emit( critter );

    m_statistics.born++;
    return true;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentFauna::Remove( const size_t index )
{
    signalElementDel.Emit( m_critters[index] );
    m_critters[index] = m_critters.back();
    m_critters.pop_back();
}

/*****************************************************************************/
/**
  * @brief Splits in two next to itself, each keeps half
 **
******************************************************************************/
void EnvironmentFauna::Breed( Critter& parent )
{
    static constexpr float TWO_PI = 6.28318530718F;

    std::uniform_real_distribution<float> angle( 0.0F, TWO_PI );

    const float half = parent.GetEnergy() * 0.5F;

    for (int n = 0; n < SPOT_TRIES; n++)
    {
        const float        a = angle( m_generator );
        const sf::Vector2f place = parent.GetPosition() + (3.0F * Critter::RADIUS) * sf::Vector2f( std::cos( a ), std::sin( a ) );

        if (Spawn( place, half ))
        {
            parent.SetEnergy( half );
            return;
        }
    }
}

/*****************************************************************************/
/**
  * @brief Below the minimum one critter per step at a random place in the zones
 **
******************************************************************************/
void EnvironmentFauna::Guard()
{
    Point2D<int> place;

    if (((int)m_critters.size() < (int)MinCritters) && ((const EnvironmentZones*)nullptr != m_zones) &&
        m_zones->RandomPointInside( m_generator, place ))
    {
        (void)Spawn( sf::Vector2f( (float)place.X(), (float)place.Y() ), std::max( (float)BirthEnergy, 1.0F ) );
    }
}

/*****************************************************************************/
/**
  * @brief Caught and starved critters go, the others decide where to run,
  *        well fed ones multiply
 **
******************************************************************************/
void EnvironmentFauna::Update( const float stepTime )
{
    (void)stepTime;

    if ((bool)Enabled == false)
    {
        return;
    }

    const float flee  = (float)std::max( (int)FleeRadius, 0 );
    const float sight = (float)std::max( (int)SightRadius, 0 );
    const float breed = std::max( (float)BreedEnergy, 1.0F );

    for (size_t n = m_critters.size(); n > 0U; n--)
    {
        Critter& critter = *m_critters[n - 1U];

        if (critter.IsEaten())
        {
            m_statistics.hunted++;
            Remove( n - 1U );
            continue;
        }

        if (critter.Live( (float)Hunger ) == false)
        {
            m_statistics.starved++;
            Remove( n - 1U );
            continue;
        }

        const sf::Vector2f& position = critter.GetPosition();

        critter.SetMeal( std::max( (float)Meal, 0.0F ) *
                         (((const EnvironmentZones*)nullptr != m_zones) ? m_zones->FoodFactor( position.x, position.y ) : 1.0F) );

        sf::Vector2f target;

        if (((const World*)nullptr != m_world) && m_world->NearestCreature( position.x, position.y, flee, target ))
        {
            critter.Steer( Critter::Mood::FLEE, target, std::max( (float)FleeSpeed, 0.0F ), m_generator );
        }
        else if ((critter.GetEnergy() < breed) && ((const EnvironmentFlora*)nullptr != m_flora) &&
                 m_flora->NearestFruit( position.x, position.y, sight, target ))
        {
            critter.Steer( Critter::Mood::GRAZE, target, std::max( (float)WanderSpeed, 0.0F ), m_generator );
        }
        else
        {
            critter.Steer( Critter::Mood::WANDER, target, std::max( (float)WanderSpeed, 0.0F ), m_generator );
        }

        if ((critter.GetEnergy() >= breed) && ((int)m_critters.size() < (int)MaxCritters))
        {
            Breed( critter );
        }
    }

    Guard();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnvironmentFauna::Statistics EnvironmentFauna::GetStatistics() const
{
    Statistics statistics = m_statistics;
    statistics.critters   = (uint32_t)m_critters.size();
    return statistics;
}
