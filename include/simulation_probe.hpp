#ifndef SIMULATION_PROBE_HPP_INCLUDED
#define SIMULATION_PROBE_HPP_INCLUDED

#include <serializable_object.hpp>

#include <SFML/Graphics/RenderWindow.hpp>

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <chrono>

class EntityFactory;
class EnergyPointsFactory;
class EnvironmentZones;
class EnvironmentMechanisms;
class EnvironmentFlora;
class EnvironmentFauna;
class Entity;

/*****************************************************************************/
/**
  * @brief One stay of a creature inside hazards, from the first to the last
  *        step with damage
 **
******************************************************************************/
struct HazardVisit
{
    uint64_t    start      = 0U;
    std::string name;
    int         generation = 0;
    uint32_t    zone       = 0U;
    uint32_t    steps      = 0U;
    float       damage     = 0.0F;
    float       distance   = 0.0F;   ///< Pixels moved inside
    float       forward    = 0.0F;   ///< Sum of the forward command 0..1
    float       turn       = 0.0F;   ///< Sum of the turn command 0..1
    float       lastX      = 0.0F;
    float       lastY      = 0.0F;
};

/*****************************************************************************/
/**
  * @brief Debug interface: records what happens in the world to files in the
  *        probe folder next to the program, for analysis outside the GUI.
  *
  *   world.csv     - one line per interval: population, zones, food, hazards,
  *                   season, plates, doors and boulders, plants and fruit, critters
  *   creatures.csv - one line per creature per interval: generation, brain
  *                   size, place, zone, energy,
  *                   damage, meals, motors, strongest danger and food seen
  *   hazards.csv   - one line per stay in a hazard: time, damage, distance
  *                   moved, motor commands inside, left or died
  *   shot_<step>.png - screenshot every ScreenshotSteps steps
  *
  * Environment variables override the stored settings (unattended runs):
  *   OPENFLATLAND_PROBE=<interval steps>   turns it on
  *   OPENFLATLAND_PROBE_SHOTS=<steps>      screenshot interval
  *   OPENFLATLAND_PROBE_STEPS=<steps>      program saves and closes after this many steps
  *   OPENFLATLAND_PROBE_SPEED=<0..5>       simulation speed at start (pause, 1x, 2x, 4x, 8x, max)
 **
******************************************************************************/
class SimulationProbe : public codeframe::Object
{
        CODEFRAME_META_CLASS_NAME( "SimulationProbe" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
                 SimulationProbe( const std::string& name, ObjectNode* parent );
        virtual ~SimulationProbe() = default;

        codeframe::Property<bool> Enabled;
        codeframe::Property<int > IntervalSteps;
        codeframe::Property<int > ScreenshotSteps;

        // Folder for the files, environment overrides are read here
        void Initialize( const std::string& directory );

        // After every simulation step
        void OnStep( EntityFactory& creatures, EnergyPointsFactory& food, const EnvironmentZones& zones, EnvironmentMechanisms& mechanisms, EnvironmentFlora& flora, const EnvironmentFauna& fauna );

        // After a frame was drawn, before it is shown
        void OnFrame( sf::RenderWindow& window );

        // Step limit of an unattended run reached
        bool WantsQuit() const;

        uint64_t GetStep() const { return m_step; }

        // Speed index of the toolbox (OPENFLATLAND_PROBE_SPEED, 0 pause .. 5 max), -1 = not set
        int GetStartSpeed() const { return m_startSpeed; }

    private:
        bool Open();
        void WriteWorld( EntityFactory& creatures, EnergyPointsFactory& food, const EnvironmentZones& zones, EnvironmentMechanisms& mechanisms, EnvironmentFlora& flora, const EnvironmentFauna& fauna );
        void WriteCreatures( EntityFactory& creatures, const EnvironmentZones& zones );
        void TrackHazards( EntityFactory& creatures, const EnvironmentZones& zones );
        void EndVisit( const HazardVisit& visit, const char* end );

        static int EnvironmentNumber( const char* name, const int fallback );

        std::string   m_directory;
        std::ofstream m_world;
        std::ofstream m_creatures;
        std::ofstream m_hazards;
        uint64_t      m_step;
        uint64_t      m_quitStep;     ///< 0 = no limit
        uint64_t      m_shotPending;  ///< Step of a screenshot to take, 0 = none
        int           m_startSpeed;
        std::chrono::steady_clock::time_point m_started;

        // Creatures inside a hazard, by address (valid only while alive), and the damage seen last step
        std::map<const Entity*, HazardVisit> m_visits;
        std::map<const Entity*, float>       m_lastDamage;
};

#endif // SIMULATION_PROBE_HPP_INCLUDED
