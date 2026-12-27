#ifndef MECHANISM_HPP_INCLUDED
#define MECHANISM_HPP_INCLUDED

#include <serializable_object.hpp>
#include <extpoint2d.hpp>

#include <algorithm>

#include "const_element.hpp"
#include "drawable_object.hpp"

/*****************************************************************************/
/**
  * @brief Moving part of the world, a box body of one kind:
  *        Boulder - heavy dynamic box, creatures push it, back home after a while
  *        Gate    - kinematic box, slides open and closed on a fixed cycle
  *        Sweeper - kinematic bar, turns around its center
  *        Plate   - sensor on the floor, pressed while creatures stand on it
  *        Door    - kinematic box, open while a plate of its link is pressed
  *                  and for a while after
  *        Edited properties rebuild the body, Pos is the home (rest) position.
  *        Driven by EnvironmentMechanisms once per step
 **
******************************************************************************/
class Mechanism : public ConstElement, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "Mechanism" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
        enum class Kind
        {
            BOULDER,
            GATE,
            SWEEPER,
            PLATE,
            DOOR,
            INVALID
        };

                 Mechanism( const std::string& name );
        virtual ~Mechanism() = default;

        codeframe::Property<std::string            > KindName;
        codeframe::Property< codeframe::Point2D<int> > Position;
        codeframe::Property< codeframe::Point2D<int> > Size;
        codeframe::Property<int                    > Angle;
        codeframe::Property< codeframe::Point2D<int> > Travel;
        codeframe::Property<float                  > Period;
        codeframe::Property<float                  > OpenShare;
        codeframe::Property<float                  > Phase;
        codeframe::Property<float                  > MoveTime;
        codeframe::Property<float                  > Speed;
        codeframe::Property<int                    > Link;
        codeframe::Property<float                  > OpenTime;
        codeframe::Property<int                    > Required;
        codeframe::Property<float                  > Density;

        Kind GetKind() const;

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;
        void synchronize( b2Body& body ) override;

        float VisionTag() const override;

        // Once per step, outside the Box2D step. Time is the simulated time [s]
        void Update( const float time, const float stepTime );

        // Plate: creatures on it in the last step, pressed when at least Required
        bool     IsPressed() const { return m_pressed; }
        uint32_t GetPresses() const { return m_presses; }

        // Door: a plate of the link is pressed, the door opens and holds
        void     Trigger();
        uint32_t GetOpenings() const { return m_openings; }

        // Boulder: distance from home [px], times brought home
        float    GetDisplacement() const;
        uint32_t GetResets() const { return m_resets; }

        // 0 closed .. 1 open (gate and door)
        float GetOpenness() const { return m_openness; }

    private:
        static constexpr float BOULDER_DAMPING  = 4.0F;  ///< Linear and angular, top view ground friction
        static constexpr float BOULDER_MOVED    = 40.0F; ///< Pixels from home that count as moved
        static constexpr float MIN_SIDE         = 4.0F;  ///< Pixels

        static const sf::Color BOULDER_COLOR;
        static const sf::Color GATE_COLOR;
        static const sf::Color SWEEPER_COLOR;
        static const sf::Color PLATE_COLOR;
        static const sf::Color PLATE_PRESSED_COLOR;
        static const sf::Color DOOR_COLOR;

        uint64_t Signature() const;
        void     Rebuild( b2Body& body );
        uint32_t CreaturesTouching( const b2Body& body ) const;
        void     SlideTo( b2Body& body, const float target, const float stepTime );
        b2Vec2   HomeMeters() const;
        float    AngleRadians() const;

        uint64_t     m_appliedSignature;
        sf::Vector2f m_drawPosition;   ///< Pixels, from the body after every step
        float        m_drawAngle;      ///< Radians
        Kind     m_kind;
        bool     m_pressed;
        uint32_t m_presses;
        uint32_t m_openings;
        uint32_t m_resets;
        float    m_holdSeconds;
        float    m_openness;
        float    m_awaySeconds;
};

#endif // MECHANISM_HPP_INCLUDED
