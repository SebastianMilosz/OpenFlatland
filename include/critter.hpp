#ifndef CRITTER_HPP_INCLUDED
#define CRITTER_HPP_INCLUDED

#include <serializable_object.hpp>

#include <random>

#include "const_element.hpp"
#include "drawable_object.hpp"

/*****************************************************************************/
/**
  * @brief Small prey animal: a dynamic body that wanders, eats fruit, runs
  *        from creatures (a bit slower than them, but quicker to turn) and is
  *        eaten when a creature touches it. Multiplies when well fed, starves
  *        when not. Owned by EnvironmentFauna, not stored in the configuration
 **
******************************************************************************/
class Critter : public ConstElement, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "Critter" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
        enum class Mood
        {
            WANDER,
            GRAZE,
            FLEE
        };

                 Critter( const std::string& name, const sf::Vector2f& position, const float energy );
        virtual ~Critter() = default;

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;
        void synchronize( b2Body& body ) override;

        float ScentStrength() const override { return m_eaten ? 0.0F : SCENT; }

        // Meal of the creature that catches it, set by the fauna every step
        void SetMeal( const float energy ) { m_meal = energy; }

        // A fruit it touched
        void Feed( const float energy ) { m_energy += energy; }

        // Hunger of one step, false when it starved
        bool Live( const float hunger );

        // Force towards the wanted velocity: away from the creature, to the fruit or wandering
        void Steer( const Mood mood, const sf::Vector2f& target, const float speed, std::mt19937& generator );

        float GetEnergy() const { return m_energy; }
        void  SetEnergy( const float energy ) { m_energy = energy; }
        bool  IsEaten() const { return m_eaten; }
        const sf::Vector2f& GetPosition() const { return m_position; }

        static constexpr float RADIUS = 7.0F; ///< Pixels

    private:
        static const sf::Color SENSE_COLOR;

        static constexpr float SCENT       = 0.6F;  ///< Weaker than a fresh fruit
        static constexpr float TURN_NOISE  = 0.25F; ///< Radians per step, wander
        static constexpr float STEER_GAIN  = 8.0F;  ///< 1/s, quick turns
        static constexpr int   STUCK_STEPS = 20;

        float        m_energy;
        float        m_meal;
        bool         m_eaten;
        float        m_heading;
        int          m_slowSteps;
        Mood         m_mood;
        sf::Vector2f m_position;   ///< Pixels, from the body after every step
};

#endif // CRITTER_HPP_INCLUDED
