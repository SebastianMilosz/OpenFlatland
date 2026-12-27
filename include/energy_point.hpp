#ifndef ENERGY_POINT_HPP_INCLUDED
#define ENERGY_POINT_HPP_INCLUDED

#include <serializable_object.hpp>

#include "const_element.hpp"
#include "drawable_object.hpp"

/*****************************************************************************/
/**
  * @brief Energy source that grows in place until a creature eats it.
  *        A permanent source rests after being eaten and grows again,
  *        a not permanent one is removed.
 **
******************************************************************************/
class EnergyPoint : public ConstElement, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "EnergyPoint" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );
        CODEFRAME_META_CONSTRUCT_PATERN( "Pos" );

    public:
                 EnergyPoint( const std::string& name, const codeframe::Point2D<int>& position );
        virtual ~EnergyPoint() = default;

        codeframe::Property< codeframe::Point2D<int> > Position;
        codeframe::Property<float>                     Energy;
        codeframe::Property<float>                     MaxEnergy;
        codeframe::Property<float>                     GrowRate;
        codeframe::Property<bool>                      Permanent;
        codeframe::Property<int>                       RegrowDelay;

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;
        void synchronize( b2Body& body ) override;

        bool IsEaten() const { return m_eaten; }

        // Energy of a meal multiplied by this (zone of the source), set by the factory
        void  SetFoodFactor( const float factor ) { m_foodFactor = factor; }
        float GetFoodFactor() const { return m_foodFactor; }

        // Growth per step multiplied by this (season), set by the factory
        void  SetGrowFactor( const float factor ) { m_growFactor = factor; }

        // 0..1, a fuller source smells stronger, a resting or eaten one does not smell
        float ScentStrength() const override;

    private:
        static constexpr float SENSOR_RADIUS = 10.0F; // pixels
        static constexpr float MIN_RADIUS    = 3.0F;  // pixels

        static const sf::Color ACTIVE_COLOR;
        static const sf::Color DORMANT_COLOR;

        void UpdateShape();
        float TakeEnergy();

        sf::CircleShape          m_shape;
        bool                     m_eaten;
        int                      m_dormantSteps;
        float                    m_foodFactor;
        float                    m_growFactor;
        codeframe::Point2D<int>  m_appliedPosition;
};

#endif // ENERGY_POINT_HPP_INCLUDED
