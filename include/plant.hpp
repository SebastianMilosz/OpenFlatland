#ifndef PLANT_HPP_INCLUDED
#define PLANT_HPP_INCLUDED

#include <serializable_object.hpp>
#include <extpoint2d.hpp>

#include "const_element.hpp"
#include "drawable_object.hpp"

/*****************************************************************************/
/**
  * @brief Plant: a small solid stem that drops fruit around it. Grows old and
  *        dies, new plants grow from fruit nobody ate. Stored in the
  *        configuration, driven by EnvironmentFlora
 **
******************************************************************************/
class Plant : public ConstElement, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "Plant" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );
        CODEFRAME_META_CONSTRUCT_PATERN( "Pos" );

    public:
                 Plant( const std::string& name, const codeframe::Point2D<int>& position );
        virtual ~Plant() = default;

        codeframe::Property< codeframe::Point2D<int> > Position;
        codeframe::Property<float                  > Age;   ///< Seconds lived
        codeframe::Property<float                  > Life;  ///< Seconds it lives, 0 = not set yet
        codeframe::Property<int                    > FruitLeft; ///< Fruit it still gives, -1 = not set yet, withers at 0

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;
        void synchronize( b2Body& body ) override;

        // Fruit growth, true when a fruit is ripe. Growth is the season factor
        bool Grow( const float stepTime, const float growth, const float fruitPeriod );

        // Start of the fruit growth, spreads plants that start together
        void SetRipeness( const float seconds ) { m_ripeness = seconds; }

        bool IsDead() const { return ((float)Life > 0.0F) && ((float)Age >= (float)Life); }

        static constexpr float RADIUS = 8.0F; ///< Pixels

    private:
        static const sf::Color SENSE_COLOR;

        float                   m_ripeness;  ///< Seconds of growth towards the next fruit
        codeframe::Point2D<int> m_appliedPosition;
};

#endif // PLANT_HPP_INCLUDED
