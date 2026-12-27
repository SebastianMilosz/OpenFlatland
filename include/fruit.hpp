#ifndef FRUIT_HPP_INCLUDED
#define FRUIT_HPP_INCLUDED

#include <serializable_object.hpp>
#include <extpoint2d.hpp>

#include "const_element.hpp"
#include "drawable_object.hpp"

/*****************************************************************************/
/**
  * @brief Fruit dropped by a plant: a small dynamic body that rolls when
  *        pushed and is eaten by the first creature touching it. Rots after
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

        bool  IsEaten() const { return m_eaten; }
        bool  IsRotten() const { return m_ageSeconds >= m_rotSeconds; }
        const sf::Vector2f& GetPosition() const { return m_position; }

        static constexpr float RADIUS = 6.0F; ///< Pixels

    private:
        static const sf::Color SENSE_COLOR;

        float        m_energy;
        float        m_rotSeconds;
        float        m_ageSeconds;
        float        m_foodFactor;
        bool         m_eaten;
        sf::Vector2f m_position;   ///< Pixels, from the body after every step
};

#endif // FRUIT_HPP_INCLUDED
