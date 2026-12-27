#include "plant.hpp"

#include <algorithm>

using namespace codeframe;

// Neutral grey brown to the vision: no food signal (green over red and blue) and no danger, only the fruit look like food
const sf::Color Plant::SENSE_COLOR = sf::Color( 110, 110, 100 );

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
Plant::Plant( const std::string& name, const codeframe::Point2D<int>& position ) :
    ConstElement( name ),
    Position( this, "Pos" , Point2D<int>( position ), cPropertyInfo().Kind( KIND_2DPOINT ).Description("Position") ),
    Age     ( this, "Age" , 0.0F                    , cPropertyInfo().Kind( KIND_REAL    ).Description("Seconds lived") ),
    Life    ( this, "Life", 0.0F                    , cPropertyInfo().Kind( KIND_REAL    ).Description("Seconds the plant lives, 0 = chosen by the flora") ),
    FruitLeft( this, "FruitLeft", -1                , cPropertyInfo().Kind( KIND_NUMBER  ).Description("Fruit the plant still gives, it withers after the last one. -1 = chosen by the flora") ),
    m_ripeness( 0.0F ),
    m_appliedPosition( position )
{
    b2CircleShape* shape = new b2CircleShape();
    shape->m_p.Set( 0, 0 );
    shape->m_radius = RADIUS / sDescriptor::PIXELS_IN_METER;

    GetDescriptor().Shape = shape;
    GetDescriptor().BodyDef.position = b2Vec2(
                                              (float)position.X()/sDescriptor::PIXELS_IN_METER,
                                              (float)position.Y()/sDescriptor::PIXELS_IN_METER
                                             );
    GetDescriptor().BodyDef.type        = b2_staticBody;
    GetDescriptor().BodyDef.userData    = (void*)this;
    GetDescriptor().FixtureDef.shape    = GetDescriptor().Shape;
    GetDescriptor().FixtureDef.friction = 0.3F;
    GetDescriptor().Color               = SENSE_COLOR;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool Plant::Grow( const float stepTime, const float growth, const float fruitPeriod )
{
    Age = (float)Age + stepTime;

    m_ripeness += stepTime * std::max( growth, 0.0F );

    if (m_ripeness >= std::max( fruitPeriod, 0.1F ))
    {
        m_ripeness = 0.0F;
        return true;
    }
    return false;
}

/*****************************************************************************/
/**
  * @brief Follows edits of the position
 **
******************************************************************************/
void Plant::synchronize( b2Body& body )
{
    const Point2D<int>& position = Position.GetConstValue();

    if ((position.X() != m_appliedPosition.X()) || (position.Y() != m_appliedPosition.Y()))
    {
        body.SetTransform( b2Vec2( (float)position.X()/sDescriptor::PIXELS_IN_METER,
                                   (float)position.Y()/sDescriptor::PIXELS_IN_METER ), 0.0F );
        m_appliedPosition = position;
    }
}

/*****************************************************************************/
/**
  * @brief Stem with leaves, paler with age
 **
******************************************************************************/
void Plant::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    const Point2D<int>& position = Position.GetConstValue();
    const float         life     = ((float)Life.GetConstValue() > 0.0F) ? (float)Life.GetConstValue() : 1.0F;
    const float         old      = std::clamp( (float)Age.GetConstValue() / life, 0.0F, 1.0F );

    sf::CircleShape leaves( RADIUS * 1.6F, 6 );
    leaves.setOrigin( { RADIUS * 1.6F, RADIUS * 1.6F } );
    leaves.setPosition( { (float)position.X(), (float)position.Y() } );
    leaves.setFillColor( sf::Color( (uint8_t)(30.0F + 90.0F * old), (uint8_t)(110.0F - 30.0F * old), 40, 150 ) );
    leaves.setOutlineColor( sf::Color( 120, 200, 120 ) );
    leaves.setOutlineThickness( 1.0F );
    target.draw( leaves, states );

    sf::CircleShape stem( RADIUS * 0.5F );
    stem.setOrigin( { RADIUS * 0.5F, RADIUS * 0.5F } );
    stem.setPosition( { (float)position.X(), (float)position.Y() } );
    stem.setFillColor( sf::Color( 110, 80, 40 ) );
    target.draw( stem, states );
}
