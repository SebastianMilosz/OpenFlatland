#ifndef HAZARD_HPP_INCLUDED
#define HAZARD_HPP_INCLUDED

#include <serializable_object.hpp>

#include "const_element.hpp"
#include "drawable_object.hpp"

/*****************************************************************************/
/**
  * @brief Dangerous area: drains energy from every creature inside it.
  *        Pure red for the vision (danger signal), creatures pass through.
  *        Placed and moved by EnvironmentZones, not stored in the configuration
 **
******************************************************************************/
class Hazard : public ConstElement, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "Hazard" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
                 Hazard( const std::string& name, const codeframe::Point2D<int>& position, const float radius, const uint32_t zone );
        virtual ~Hazard() = default;

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;
        void synchronize( b2Body& body ) override;

        // New place, the body follows on the next synchronize
        void MoveTo( const codeframe::Point2D<int>& position );

        void     SetDamage( const float damage ) { m_damage = damage; }
        float    GetDamage() const { return m_damage; }
        uint32_t GetZone() const { return m_zone; }
        float    GetRadius() const { return m_radius; }

        // Steps left at this place, false when it is time to move
        void SetLifeSteps( const int steps ) { m_lifeSteps = steps; }
        bool TickLife() { return (--m_lifeSteps > 0); }

        static const sf::Color SENSE_COLOR; ///< Seen by the vision, pure red = danger signal 1

    private:
        static const sf::Color FILL_COLOR;
        static const sf::Color OUTLINE_COLOR;

        float                   m_radius;   // pixels
        float                   m_damage;   // energy per step
        uint32_t                m_zone;
        int                     m_lifeSteps;
        codeframe::Point2D<int> m_position;
        codeframe::Point2D<int> m_appliedPosition;
};

#endif // HAZARD_HPP_INCLUDED
