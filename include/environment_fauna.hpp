#ifndef ENVIRONMENT_FAUNA_HPP_INCLUDED
#define ENVIRONMENT_FAUNA_HPP_INCLUDED

#include <sigslot.h>
#include <serializable_object.hpp>

#include <random>
#include <vector>

#include "critter.hpp"

class World;
class EnvironmentZones;
class EnvironmentFlora;

/*****************************************************************************/
/**
  * @brief Prey animals (Critter): they graze fruit, run from creatures and
  *        multiply when well fed. Hunted out they become rare, left alone they
  *        spread, the hunters follow. Critters are not stored, the settings are
 **
******************************************************************************/
class EnvironmentFauna : public codeframe::Object
{
        CODEFRAME_META_CLASS_NAME( "EnvironmentFauna" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
        struct Statistics
        {
            uint32_t critters = 0U;
            uint32_t born     = 0U;  ///< Since the start, from well fed critters and the guard
            uint32_t hunted   = 0U;  ///< Since the start, eaten by creatures
            uint32_t starved  = 0U;  ///< Since the start
        };

                 EnvironmentFauna( const std::string& name, ObjectNode* parent );
        virtual ~EnvironmentFauna() = default;

        codeframe::Property<bool > Enabled;
        codeframe::Property<int  > MinCritters;
        codeframe::Property<int  > MaxCritters;
        codeframe::Property<float> Meal;
        codeframe::Property<float> BirthEnergy;
        codeframe::Property<float> BreedEnergy;
        codeframe::Property<float> Hunger;
        codeframe::Property<float> WanderSpeed;
        codeframe::Property<float> FleeSpeed;
        codeframe::Property<int  > FleeRadius;
        codeframe::Property<int  > SightRadius;

        // Free places and creatures (World), meal value and places (zones), fruit (flora)
        void SetSources( const World* world, const EnvironmentZones* zones, const EnvironmentFlora* flora );

        // Once per step, after the world was synchronized
        void Update( const float stepTime );

        Statistics GetStatistics() const;

        signal1< smart_ptr<ConstElement> > signalElementAdd;
        signal1< smart_ptr<ConstElement> > signalElementDel;

    private:
        static constexpr int SPOT_TRIES = 8;

        bool Spawn( const sf::Vector2f& position, const float energy );
        void Remove( const size_t index );
        void Breed( Critter& parent );
        void Guard();

        const World*                     m_world = nullptr;
        const EnvironmentZones*          m_zones = nullptr;
        const EnvironmentFlora*          m_flora = nullptr;
        std::vector< smart_ptr<Critter> > m_critters;
        std::mt19937                     m_generator;
        Statistics                       m_statistics;
};

#endif // ENVIRONMENT_FAUNA_HPP_INCLUDED
