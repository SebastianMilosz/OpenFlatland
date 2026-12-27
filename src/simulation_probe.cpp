#include "simulation_probe.hpp"
#include "entity_factory.hpp"
#include "energy_points_factory.hpp"
#include "environment_zones.hpp"
#include "environment_mechanisms.hpp"
#include "environment_flora.hpp"
#include "environment_fauna.hpp"

#include <utilities/LoggerUtilities.h>

#include <SFML/Graphics/Texture.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <vector>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
SimulationProbe::SimulationProbe( const std::string& name, ObjectNode* parent ) :
    Object( name, parent ),
    Enabled        ( this, "Enabled"        , false, cPropertyInfo().Kind( KIND_LOGIC  ).Description("Record the world to the probe folder next to the program") ),
    IntervalSteps  ( this, "IntervalSteps"  , 60   , cPropertyInfo().Kind( KIND_NUMBER ).Description("Steps between two records, 60 = one per simulated second") ),
    ScreenshotSteps( this, "ScreenshotSteps", 0    , cPropertyInfo().Kind( KIND_NUMBER ).Description("Steps between two screenshots, 0 = none") ),
    m_step( 0U ),
    m_quitStep( 0U ),
    m_shotPending( 0U ),
    m_startSpeed( -1 )
{
}

/*****************************************************************************/
/**
  * @brief Number from the environment, fallback when not set or not a number
 **
******************************************************************************/
int SimulationProbe::EnvironmentNumber( const char* name, const int fallback )
{
    const char* text = std::getenv( name );

    if ((text == nullptr) || (*text == '\0'))
    {
        return fallback;
    }

    char*      end   = nullptr;
    const long value = std::strtol( text, &end, 10 );

    return ((end != text) && (value >= 0L)) ? (int)value : fallback;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SimulationProbe::Initialize( const std::string& directory )
{
    m_directory = directory;

    const int interval = EnvironmentNumber( "OPENFLATLAND_PROBE", -1 );

    if (interval >= 0)
    {
        Enabled       = true;
        IntervalSteps = std::max( interval, 1 );
    }

    ScreenshotSteps = EnvironmentNumber( "OPENFLATLAND_PROBE_SHOTS", (int)ScreenshotSteps );
    m_quitStep      = (uint64_t)EnvironmentNumber( "OPENFLATLAND_PROBE_STEPS", 0 );
    m_startSpeed    = EnvironmentNumber( "OPENFLATLAND_PROBE_SPEED", -1 );

    if ((bool)Enabled == true)
    {
        LOGGER( LOG_INFO << "Probe on: every " << (int)IntervalSteps << " steps to " << m_directory
                         << ((m_quitStep > 0U) ? ", closes after " + std::to_string( m_quitStep ) + " steps" : std::string()) );
    }
}

/*****************************************************************************/
/**
  * @brief Files are opened on the first record, a new run starts new files
 **
******************************************************************************/
bool SimulationProbe::Open()
{
    if (m_world.is_open() && m_creatures.is_open() && m_hazards.is_open())
    {
        return true;
    }

    std::error_code error;
    std::filesystem::create_directories( m_directory, error );

    m_world.open( m_directory + "/world.csv", std::ios::trunc );
    m_creatures.open( m_directory + "/creatures.csv", std::ios::trunc );
    m_hazards.open( m_directory + "/hazards.csv", std::ios::trunc );

    if ((m_world.is_open() == false) || (m_creatures.is_open() == false) || (m_hazards.is_open() == false))
    {
        LOGGER( LOG_WARNING << "Probe: can not write to " << m_directory );
        Enabled = false;
        return false;
    }

    m_started = std::chrono::steady_clock::now();
    m_world     << "step,seconds,creatures,zone_counts,food_points,food_energy,hazards,mean_energy,mean_gained,mean_damage,season,plate_presses,door_openings,doors_open,gates_open,boulders_moved,boulder_resets,plants,fruit,fruit_eaten,fruit_rotten,plants_sprouted,plants_withered,critters,critters_born,critters_hunted,critters_starved\n";
    m_hazards   << "start_step,name,generation,zone,steps,damage,distance_px,forward_cmd,turn_cmd,end\n";
    m_creatures << "step,name,generation,brain,x,y,zone,energy,gained,damage,meals,age,motor_left,motor_right,motor_forward,danger_seen,food_seen,predator,prey_gained\n";
    return true;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool SimulationProbe::WantsQuit() const
{
    return (m_quitStep > 0U) && (m_step >= m_quitStep);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SimulationProbe::OnStep( EntityFactory& creatures, EnergyPointsFactory& food, const EnvironmentZones& zones, EnvironmentMechanisms& mechanisms, EnvironmentFlora& flora, const EnvironmentFauna& fauna )
{
    m_step++;

    if ((bool)Enabled == false)
    {
        return;
    }

    const int shots = (int)ScreenshotSteps;

    if ((shots > 0) && ((m_step % (uint64_t)shots) == 0U))
    {
        m_shotPending = m_step;
    }

    if (Open() == false)
    {
        return;
    }

    TrackHazards( creatures, zones );

    if ((m_step % (uint64_t)std::max( (int)IntervalSteps, 1 )) != 0U)
    {
        return;
    }

    WriteWorld( creatures, food, zones, mechanisms, flora, fauna );
    WriteCreatures( creatures, zones );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SimulationProbe::WriteWorld( EntityFactory& creatures, EnergyPointsFactory& food, const EnvironmentZones& zones, EnvironmentMechanisms& mechanisms, EnvironmentFlora& flora, const EnvironmentFauna& fauna )
{
    uint32_t count  = 0U;
    float    energy = 0.0F;
    float    gained = 0.0F;
    float    damage = 0.0F;

    for (unsigned int n = 0U; n < creatures.Count(); n++)
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( creatures.Get( n ) );

        if (smart_ptr_isValid( entity ))
        {
            count++;
            energy += (float)entity->Energy().Energy;
            gained += entity->Energy().GetEnergyGained();
            damage += entity->Energy().GetDamageTaken();
        }
    }

    uint32_t points     = 0U;
    float    foodEnergy = 0.0F;

    for (unsigned int n = 0U; n < food.Count(); n++)
    {
        smart_ptr<EnergyPoint> point = smart_dynamic_pointer_cast<EnergyPoint>( food.Get( n ) );

        if (smart_ptr_isValid( point ))
        {
            points++;
            foodEnergy += (float)point->Energy * point->GetFoodFactor();
        }
    }

    std::string zoneCounts;
    for (const uint32_t zoneCount : zones.GetCreatureCounts())
    {
        zoneCounts += (zoneCounts.empty() ? "" : "|") + std::to_string( zoneCount );
    }

    const float divisor = (float)std::max( count, 1U );

    const float seconds = std::chrono::duration<float>( std::chrono::steady_clock::now() - m_started ).count();

    const EnvironmentMechanisms::Statistics parts = mechanisms.GetStatistics();
    const EnvironmentFlora::Statistics      plants = flora.GetStatistics();
    const EnvironmentFauna::Statistics      prey   = fauna.GetStatistics();

    m_world << m_step << ',' << seconds << ',' << count << ',' << zoneCounts << ',' << points << ',' << foodEnergy << ','
            << zones.GetHazardCount() << ',' << energy / divisor << ',' << gained / divisor << ',' << damage / divisor << ','
            << food.GetSeasonFactor() << ',' << parts.platePresses << ',' << parts.doorOpenings << ',' << parts.doorsOpen << ',' << parts.gatesOpen << ','
            << parts.bouldersMoved << ',' << parts.boulderResets << ','
            << plants.plants << ',' << plants.fruit << ',' << plants.fruitEaten << ',' << plants.fruitRotten << ','
            << plants.sprouted << ',' << plants.withered << ','
            << prey.critters << ',' << prey.born << ',' << prey.hunted << ',' << prey.starved << '\n';
    m_world.flush();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SimulationProbe::WriteCreatures( EntityFactory& creatures, const EnvironmentZones& zones )
{
    for (unsigned int n = 0U; n < creatures.Count(); n++)
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( creatures.Get( n ) );

        if ((smart_ptr_isValid( entity ) == false) || ((const b2Body*)nullptr == entity->GetDescriptor().Body))
        {
            continue;
        }

        const b2Vec2        position = PhysicsBody::sDescriptor::Meters2Pixels( entity->GetDescriptor().Body->GetPosition() );
        EntityEnergy&       energy   = entity->Energy();
        const auto&         motors   = entity->GetEngine().Output.GetConstValue();
        const auto&         danger   = entity->Vision().GetConstDangerVector();
        const auto&         rays     = entity->Vision().GetConstVisionVector();

        float dangerSeen = 0.0F;
        for (const float value : danger)
        {
            dangerSeen = std::max( dangerSeen, value );
        }

        // Same meaning as the food signal of the vision input
        float foodSeen = 0.0F;
        for (const RayData& ray : rays)
        {
            const float red   = (float)((ray.Fixture >> 24U) & 0xFFU);
            const float green = (float)((ray.Fixture >> 16U) & 0xFFU);
            const float blue  = (float)((ray.Fixture >>  8U) & 0xFFU);
            foodSeen = std::max( foodSeen, std::clamp( (green - std::fmax( red, blue )) / 255.0F, 0.0F, 1.0F ) );
        }

        m_creatures << m_step << ',' << entity->Identity().ObjectName() << ',' << (int)entity->Generation << ',' << entity->GetEngine().GetNetwork().GetSide() << ',' << (int)position.x << ',' << (int)position.y << ','
                    << zones.ZoneOf( position.x, position.y ) << ',' << (float)energy.Energy << ',' << energy.GetEnergyGained() << ','
                    << energy.GetDamageTaken() << ',' << energy.GetMeals() << ',' << energy.GetAgeSteps() << ','
                    << ((motors.size() > 0U) ? motors[0] : 0.0F) << ',' << ((motors.size() > 1U) ? motors[1] : 0.0F) << ','
                    << ((motors.size() > 2U) ? motors[2] : 0.0F) << ','
                    << dangerSeen << ',' << foodSeen << ',' << (((bool)energy.Predator == true) ? 1 : 0) << ',' << energy.GetPreyGained() << '\n';
    }
    m_creatures.flush();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SimulationProbe::OnFrame( sf::RenderWindow& window )
{
    if ((m_shotPending == 0U) || ((bool)Enabled == false))
    {
        return;
    }

    std::error_code error;
    std::filesystem::create_directories( m_directory, error );

    sf::Texture texture( window.getSize() );
    texture.update( window );

    const std::string path = m_directory + "/shot_" + std::to_string( m_shotPending ) + ".png";

    if (texture.copyToImage().saveToFile( path ) == false)
    {
        LOGGER( LOG_WARNING << "Probe: screenshot " << path << " not saved" );
    }
    m_shotPending = 0U;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SimulationProbe::EndVisit( const HazardVisit& visit, const char* end )
{
    const float steps = (float)std::max( visit.steps, 1U );

    m_hazards << visit.start << ',' << visit.name << ',' << visit.generation << ',' << visit.zone << ',' << visit.steps << ','
              << visit.damage << ',' << visit.distance << ',' << visit.forward / steps << ',' << visit.turn / steps << ',' << end << '\n';
}

/*****************************************************************************/
/**
  * @brief Every step: a creature that lost energy to a hazard since the last
  *        step is inside one. A stay ends when the damage stops (left) or the
  *        creature is gone (died)
 **
******************************************************************************/
void SimulationProbe::TrackHazards( EntityFactory& creatures, const EnvironmentZones& zones )
{
    std::map<const Entity*, float> damageNow;

    for (unsigned int n = 0U; n < creatures.Count(); n++)
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( creatures.Get( n ) );

        if ((smart_ptr_isValid( entity ) == false) || ((const b2Body*)nullptr == entity->GetDescriptor().Body))
        {
            continue;
        }

        const Entity* key    = smart_ptr_getRaw( entity );
        const float   damage = entity->Energy().GetDamageTaken();
        damageNow[key] = damage;

        auto last = m_lastDamage.find( key );
        if (last == m_lastDamage.end())
        {
            continue; // first seen, or a new creature at an old address
        }

        const float delta = damage - last->second;
        auto        visit = m_visits.find( key );

        if (delta <= 0.0F)
        {
            if (visit != m_visits.end())
            {
                EndVisit( visit->second, "left" );
                m_visits.erase( visit );
            }
            continue;
        }

        const b2Vec2  position = PhysicsBody::sDescriptor::Meters2Pixels( entity->GetDescriptor().Body->GetPosition() );
        const auto&   motors   = entity->GetEngine().Output.GetConstValue();
        const float   rateFull = std::max( (float)entity->Motion().MotorRateFull, 0.001F );
        const float   left     = (motors.size() > 0U) ? motors[0] : 0.0F;
        const float   right    = (motors.size() > 1U) ? motors[1] : 0.0F;
        const float   forward  = (motors.size() > 2U) ? motors[2] : 0.0F;

        if (visit == m_visits.end())
        {
            HazardVisit fresh;
            fresh.start      = m_step;
            fresh.name       = entity->Identity().ObjectName();
            fresh.generation = (int)entity->Generation;
            fresh.zone       = zones.ZoneOf( position.x, position.y );
            fresh.lastX      = position.x;
            fresh.lastY      = position.y;
            visit = m_visits.emplace( key, fresh ).first;
        }

        HazardVisit& stay = visit->second;
        const float  dx   = position.x - stay.lastX;
        const float  dy   = position.y - stay.lastY;

        stay.steps++;
        stay.damage   += delta;
        stay.distance += std::sqrt( dx * dx + dy * dy );
        stay.forward  += std::clamp( forward / rateFull, 0.0F, 1.0F );
        stay.turn     += std::clamp( std::fabs( left - right ) / rateFull, 0.0F, 1.0F );
        stay.lastX     = position.x;
        stay.lastY     = position.y;
    }

    // Creatures gone while inside a hazard died there
    for (auto it = m_visits.begin(); it != m_visits.end();)
    {
        if (damageNow.find( it->first ) == damageNow.end())
        {
            EndVisit( it->second, "died" );
            it = m_visits.erase( it );
        }
        else
        {
            ++it;
        }
    }

    m_lastDamage.swap( damageNow );

    if ((m_step % 600U) == 0U)
    {
        m_hazards.flush();
    }
}
