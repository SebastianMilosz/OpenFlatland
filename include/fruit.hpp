#ifndef FRUIT_HPP_INCLUDED
#define FRUIT_HPP_INCLUDED

#include <serializable_object.hpp>
#include <extpoint2d.hpp>

#include <random>

#include "const_element.hpp"
#include "drawable_object.hpp"

/*****************************************************************************/
/**
  * @brief Fruit dropped by a plant: a small dynamic body that crawls slowly
  *        (it must be caught), rolls when pushed and is eaten by the first
  *        creature touching it. Rots after
  *        a while, an uneaten fruit may grow into a new plant.
  *        Owned by EnvironmentFlora, not stored in the configuration
 **
******************************************************************************/
class Fruit : public ConstElement, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "Fruit" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
                 Fruit( const std::string& name, const codeframe::Point2D<int>& position, const float energy, const float rotSeconds );
        virtual ~Fruit() = default;

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;
        void synchronize( b2Body& body ) override;

        // Fresh fruit smells strongest, rotting fruit fades
        float ScentStrength() const override;

        // Energy of a meal multiplied by this (zone of the fruit), set by the flora
        void SetFoodFactor( const float factor ) { m_foodFactor = factor; }

        // Once per step: age
        void Tick( const float stepTime ) { m_ageSeconds += stepTime; }

        // Crawls: force toward a slowly turning heading, turns away when held by an obstacle
        void Crawl( const float speed, std::mt19937& generator );
        void SetHeading( const float heading ) { m_heading = heading; }

        bool  IsEaten() const { return m_eaten; }
        bool  IsRotten() const { return m_ageSeconds >= m_rotSeconds; }
        const sf::Vector2f& GetPosition() const { return m_position; }

        static constexpr float RADIUS         = 6.0F; ///< Pixels
        static constexpr float SCENT_BUILD_UP = 3.0F; ///< Seconds until a fallen fruit smells fully

    private:
        static const sf::Color SENSE_COLOR;

        static constexpr float TURN_NOISE  = 0.2F;  ///< Radians per step, the crawl wanders
        static constexpr float STEER_GAIN  = 4.0F;  ///< 1/s, how fast it reaches its crawl speed
        static constexpr int   STUCK_STEPS = 30;    ///< Slow this long: turns away

        float        m_heading   = 0.0F;
        int          m_slowSteps = 0;
        float        m_energy;
        float        m_rotSeconds;
        float        m_ageSeconds;
        float        m_foodFactor;
        bool         m_eaten;
        sf::Vector2f m_position;   ///< Pixels, from the body after every step
};

#endif // FRUIT_HPP_INCLUDED
