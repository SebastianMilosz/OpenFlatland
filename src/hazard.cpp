#include "hazard.hpp"
#include "entity_shell.hpp"

using namespace codeframe;

const sf::Color Hazard::SENSE_COLOR   = sf::Color( 255,  0,  0 );
const sf::Color Hazard::FILL_COLOR    = sf::Color( 255,  0,  0,  55 );
const sf::Color Hazard::OUTLINE_COLOR = sf::Color( 255, 70, 70, 200 );

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
Hazard::Hazard( const std::string& name, const codeframe::Point2D<int>& position, const float radius, const uint32_t zone ) :
    ConstElement( name ),
    m_radius( radius ),
    m_damage( 0.0F ),
    m_zone( zone ),
    m_lifeSteps( 0 ),
    m_position( position ),
    m_appliedPosition( position )
{
    b2CircleShape* shape = new b2CircleShape();
    shape->m_p.Set(0, 0);
    shape->m_radius = radius/sDescriptor::PIXELS_IN_METER;

    GetDescriptor().Shape = shape;
    GetDescriptor().BodyDef.position = b2Vec2(
                                              (float)position.X()/sDescriptor::PIXELS_IN_METER,
                                              (float)position.Y()/sDescriptor::PIXELS_IN_METER
                                             );
    GetDescriptor().BodyDef.type        = b2_staticBody;
    GetDescriptor().BodyDef.userData    = (void*)this;
    GetDescriptor().FixtureDef.shape    = GetDescriptor().Shape;
    GetDescriptor().FixtureDef.isSensor = true; // creatures pass through, vision rays still see it
    GetDescriptor().Color               = SENSE_COLOR;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void Hazard::MoveTo( const codeframe::Point2D<int>& position )
{
    m_position = position;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void Hazard::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    sf::CircleShape shape( m_radius );

    shape.setOrigin({ m_radius, m_radius });
    shape.setPosition({ (float)m_position.X(), (float)m_position.Y() });
    shape.setFillColor( FILL_COLOR );
    shape.setOutlineColor( OUTLINE_COLOR );
    shape.setOutlineThickness( 1.5F );
    target.draw( shape, states );
}

/*****************************************************************************/
/**
  * @brief Follows a move, drains every creature inside
 **
******************************************************************************/
void Hazard::synchronize( b2Body& body )
{
    if ((m_position.X() != m_appliedPosition.X()) || (m_position.Y() != m_appliedPosition.Y()))
    {
        body.SetTransform( b2Vec2( (float)m_position.X()/sDescriptor::PIXELS_IN_METER,
                                   (float)m_position.Y()/sDescriptor::PIXELS_IN_METER ), 0.0F );
        m_appliedPosition = m_position;
    }

    for (b2ContactEdge* edge = body.GetContactList(); edge != nullptr; edge = edge->next)
    {
        if (edge->contact->IsTouching() == false)
        {
            continue;
        }

        PhysicsBody* otherBody = static_cast<PhysicsBody*>( edge->other->GetUserData() );
        EntityShell* shell     = dynamic_cast<EntityShell*>( otherBody );

        if ((EntityShell*)nullptr != shell)
        {
            shell->Energy().Drain( m_damage );
        }
    }
}
