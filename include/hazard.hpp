#ifndef HAZARD_HPP_INCLUDED
#define HAZARD_HPP_INCLUDED

#include <serializable_object.hpp>

#include <random>

#include "const_element.hpp"
#include "drawable_object.hpp"

/*****************************************************************************/
/**
  * @brief Dangerous area: drains energy from every creature it touches.
  *        Pure red for the vision (danger signal).
  *        Still: a sensor creatures pass through, moved now and then by the zones.
  *        Drifting: a solid body that wanders slowly, bounces off walls, pushes
  *        and is pushed, and turns back when it leaves its zone.
  *        Placed by EnvironmentZones, not stored in the configuration
 **
******************************************************************************/
class Hazard : public ConstElement, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "Hazard" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
                 Hazard( const std::string& name, const codeframe::Point2D<int>& position, const float radius, const uint32_t zone, const bool drifting = false );
        virtual ~Hazard() = default;

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;
        void synchronize( b2Body& body ) override;

        // New place, the body follows on the next synchronize (still hazards)
        void MoveTo( const codeframe::Point2D<int>& position );

        // Drifting: force towards the wander heading, home when it is out of its zone
        void Steer( const float speed, const bool inZone, std::mt19937& generator );

        void     SetDamage( const float damage ) { m_damage = damage; }
        float    GetDamage() const { return m_damage; }
        uint32_t GetZone() const { return m_zone; }
        float    GetRadius() const { return m_radius; }
        bool     IsDrifting() const { return m_drifting; }
        const codeframe::Point2D<int>& GetPosition() const { return m_position; }

        // Steps left at this place, false when it is time to move
        void SetLifeSteps( const int steps ) { m_lifeSteps = steps; }
        bool TickLife() { return (--m_lifeSteps > 0); }

        static const sf::Color SENSE_COLOR; ///< Seen by the vision, pure red = danger signal 1

    private:
        static const sf::Color FILL_COLOR;
        static const sf::Color OUTLINE_COLOR;
        static const sf::Color DRIFT_COLOR;

        static constexpr float TURN_NOISE    = 0.15F; ///< Radians per step, wander
        static constexpr float STEER_GAIN    = 3.0F;  ///< 1/s, how fast it reaches the wanted velocity
        static constexpr int   STUCK_STEPS   = 30;    ///< Slow this long: turns away from the wall

        float                   m_radius;   // pixels
        float                   m_damage;   // energy per step
        uint32_t                m_zone;
        int                     m_lifeSteps;
        bool                    m_drifting;
        float                   m_heading;  // radians
        int                     m_slowSteps;
        codeframe::Point2D<int> m_home;
        codeframe::Point2D<int> m_position;
        codeframe::Point2D<int> m_appliedPosition;
};

#endif // HAZARD_HPP_INCLUDED
