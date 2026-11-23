#ifndef ENERGY_POINT_HPP_INCLUDED
#define ENERGY_POINT_HPP_INCLUDED

#include <serializable_object.hpp>

#include "const_element.hpp"
#include "drawable_object.hpp"

/*****************************************************************************/
/**
  * @brief Energy source that grows in place until a creature eats it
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

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;
        void synchronize( b2Body& body ) override;

        bool IsEaten() const { return m_eaten; }

    private:
        static constexpr float SENSOR_RADIUS = 10.0F; // pixels
        static constexpr float MIN_RADIUS    = 3.0F;  // pixels

        void UpdateShape();

        sf::CircleShape m_shape;
        bool            m_eaten;
};

#endif // ENERGY_POINT_HPP_INCLUDED
